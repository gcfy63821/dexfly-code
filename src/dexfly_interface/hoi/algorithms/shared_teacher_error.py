"""State-conditioned fingertip features inside the shared teacher actor."""

import copy

import torch
from rsl_rl.modules import ActorCritic
from torch.distributions import Normal

from dexfly_interface.hoi.benchmark.hand_fk import HandFK


def servo_error_adapter_input(encoded, raw, action_scale, action_offset, context_start):
    # Pure-hand context slots are reused only inside the tip correction module.
    result = encoded.clone()
    result[:, context_start : context_start + 22] = (
        raw[:, 44:66].clamp(-1, 1) * action_scale + action_offset - raw[:, :22]
    ) / 0.1
    return result


def servo_error_action_skip(raw, action_scale, action_offset, gain):
    normalized_q = (raw[:, :22] - action_offset) / action_scale
    return gain.tanh() * (raw[:, 44:66].clamp(-1, 1) - normalized_q)


def tip_error_features(raw, fk, scale):
    return (raw[:, 140:155] - fk(raw[:, :22]).flatten(1)) / scale


def holding_correction_weight(raw, fk, error_scale, velocity_scale):
    """Smooth holding emphasis from current tip error and measured velocity."""
    tips, jacobian = fk.with_jacobian(raw[:, :22])
    error = (raw[:, 140:155].reshape(-1, 5, 3) - tips).norm(dim=-1).amax(dim=-1)
    velocity = (
        torch.einsum("btij,bj->bti", jacobian.reshape(-1, 5, 3, 22), raw[:, 22:44])
        .norm(dim=-1)
        .amax(dim=-1)
    )
    enabled = (raw[:, 155] < 0.5) & (raw[:, 139] < 0.5)
    return enabled.to(raw.dtype) * torch.exp(
        -(error / error_scale).square() - (velocity / velocity_scale).square()
    )


class SharedTeacherErrorActorCritic(ActorCritic):
    """Keep public observations156; give the actor explicit Cartesian errors."""

    policy_observation_width = 156

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions,
        tip_error_scale=0.01,
        self_pad_contact_features=False,
        phalanx_contact_features=False,
        command_velocity_features=False,
        measured_tip_acceleration_features=False,
        **kwargs,
    ):
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        if (
            sum(
                (
                    bool(self_pad_contact_features),
                    bool(phalanx_contact_features),
                    bool(command_velocity_features),
                    bool(measured_tip_acceleration_features),
                )
            )
            > 1
        ):
            raise ValueError("choose pad or phalanx feedback")
        expected = (
            171
            if (command_velocity_features or measured_tip_acceleration_features)
            else (201 if phalanx_contact_features else (161 if self_pad_contact_features else 156))
        )
        if self.actor[0].in_features != expected or tip_error_scale <= 0:
            raise ValueError("requires shared observation156 and positive error scale")
        first = self.actor[0]
        expanded = torch.nn.Linear(171, first.out_features)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:, :156].copy_(first.weight[:, :156])
            expanded.bias.copy_(first.bias)
        self.actor[0] = expanded
        self.register_buffer("tip_error_scale", torch.tensor(float(tip_error_scale)))
        if self_pad_contact_features:
            self.register_buffer("self_pad_contact_features", torch.tensor(True))
            self.policy_observation_width = 161
        if phalanx_contact_features:
            self.register_buffer("phalanx_contact_features", torch.tensor(True))
            self.policy_observation_width = 201
        if command_velocity_features:
            self.register_buffer("command_velocity_features", torch.tensor(True))
            self.policy_observation_width = 171
        if measured_tip_acceleration_features:
            self.register_buffer("measured_tip_acceleration_features", torch.tensor(True))
            self.policy_observation_width = 171
        self._error_fk = None

    def _mean_action(self, normalized):
        norm = self.actor_obs_normalizer
        raw = (
            normalized * (norm._std + norm.eps) + norm._mean
            if hasattr(norm, "_mean")
            else normalized
        )
        if self._error_fk is None or torch.device(self._error_fk.device) != raw.device:
            self._error_fk = HandFK(raw.device)
        error = tip_error_features(raw, self._error_fk, self.tip_error_scale)
        return self.actor(torch.cat((normalized[:, :156], error), dim=-1))

    def update_distribution(self, obs):
        mean = self._mean_action(obs)
        std = (self.std if self.noise_std_type == "scalar" else self.log_std.exp()).expand_as(mean)
        self.distribution = Normal(mean, std)

    def act_inference(self, obs):
        return self._mean_action(self.actor_obs_normalizer(self.get_actor_obs(obs)))


class SharedTeacherNullspaceActorCritic(SharedTeacherErrorActorCritic):
    """Fixed state-dependent full Gaussian; mean executor stays unchanged."""

    def __init__(self, *args, nullspace_noise_std=0.03, exploration_action_scale=None, **kwargs):
        super().__init__(*args, **kwargs)
        if exploration_action_scale is None or len(exploration_action_scale) != 22:
            raise ValueError("exploration requires 22 actuator scales")
        if not 0 < nullspace_noise_std < float("inf"):
            raise ValueError("nullspace noise must be finite and positive")
        self.register_buffer("exploration_action_scale", torch.tensor(exploration_action_scale))
        self.register_buffer("nullspace_noise_std", torch.tensor(float(nullspace_noise_std)))
        (self.std if self.noise_std_type == "scalar" else self.log_std).requires_grad_(False)

    def update_distribution(self, obs):
        from torch.distributions import MultivariateNormal

        from dexfly_interface.hoi.benchmark.hand_exploration import (
            fingertip_nullspace_projector,
        )

        mean = self._mean_action(obs)
        norm = self.actor_obs_normalizer
        raw = obs * (norm._std + norm.eps) + norm._mean if hasattr(norm, "_mean") else obs
        with torch.no_grad():
            projection = fingertip_nullspace_projector(
                self._error_fk, raw[:, :22], self.exploration_action_scale
            )
            tip = (raw[:, 155] < 0.5).to(mean.dtype)
            std = self.std if self.noise_std_type == "scalar" else self.log_std.exp()
            covariance = torch.diag_embed(std.square().expand_as(mean))
            covariance = covariance + self.nullspace_noise_std.square() * tip[:, None, None] * (
                projection @ projection.transpose(1, 2)
            )
        self.distribution = MultivariateNormal(
            mean, covariance_matrix=covariance, validate_args=False
        )

    @property
    def entropy(self):
        return self.distribution.entropy()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions)

    def fixed_covariance_kl(self, old_mean):
        delta = (self.action_mean - old_mean).unsqueeze(-1)
        solved = torch.cholesky_solve(delta, self.distribution.scale_tril)
        return 0.5 * (delta.transpose(1, 2) @ solved).flatten()


def measured_tip_velocity_features(raw, fk, scale):
    _, jacobian = fk.with_jacobian(raw[:, :22])
    return torch.einsum("bij,bj->bi", jacobian, raw[:, 22:44]) / scale


class SharedTeacherTipAdaptedActorCritic(SharedTeacherErrorActorCritic):
    """One teacher executor with a learned correction for object-free tip commands."""

    def __init__(
        self,
        *args,
        tip_adapter_width=128,
        tip_velocity_features=False,
        tip_velocity_scale=0.1,
        pure_tip_actor=False,
        local_direction_features=False,
        servo_error_features=False,
        servo_error_skip=False,
        servo_action_scale=None,
        servo_action_offset=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if tip_velocity_features:
            if not 0 < tip_velocity_scale < float("inf"):
                raise ValueError("tip velocity scale must be finite positive")
            self.register_buffer("tip_velocity_scale", torch.tensor(float(tip_velocity_scale)))
        self.tip_adapter = torch.nn.Sequential(
            torch.nn.Linear(
                (193 if local_direction_features else 171)
                + (
                    15
                    if (
                        hasattr(self, "command_velocity_features")
                        or hasattr(self, "measured_tip_acceleration_features")
                    )
                    else (
                        45
                        if hasattr(self, "phalanx_contact_features")
                        else (5 if hasattr(self, "self_pad_contact_features") else 0)
                    )
                )
                + (15 if tip_velocity_features else 0),
                tip_adapter_width,
            ),
            torch.nn.ELU(),
            torch.nn.Linear(tip_adapter_width, tip_adapter_width),
            torch.nn.ELU(),
            torch.nn.Linear(tip_adapter_width, 22),
        )
        if local_direction_features:
            if not servo_error_features:
                raise ValueError("local direction needs actuator mapping and servo features")
            self.register_buffer("local_direction_features", torch.tensor(True))
        if servo_error_features:
            if (
                servo_action_scale is None
                or servo_action_offset is None
                or len(servo_action_scale) != 22
                or len(servo_action_offset) != 22
            ):
                raise ValueError("servo features require 22 actuator scales and offsets")
            self.register_buffer("servo_action_scale", torch.tensor(servo_action_scale))
            self.register_buffer("servo_action_offset", torch.tensor(servo_action_offset))
        if servo_error_skip:
            if not servo_error_features or (self.servo_action_scale <= 0).any():
                raise ValueError(
                    "servo skip requires positive actuator scales and measured servo features"
                )
            self.register_buffer("servo_error_skip", torch.tensor(True))
            self.servo_error_skip_gain = torch.nn.Parameter(torch.zeros(22))
        torch.nn.init.zeros_(self.tip_adapter[-1].weight)
        torch.nn.init.zeros_(self.tip_adapter[-1].bias)
        for parameter in self.actor.parameters():
            parameter.requires_grad_(False)
        if pure_tip_actor:
            self.tip_actor = copy.deepcopy(self.actor)
            for parameter in self.tip_actor.parameters():
                parameter.requires_grad_(True)
        if hasattr(self.actor_obs_normalizer, "until"):
            self.actor_obs_normalizer.until = 0

    def _mean_action(self, normalized):
        base = super()._mean_action(normalized)
        norm = self.actor_obs_normalizer
        raw = (
            normalized * (norm._std + norm.eps) + norm._mean
            if hasattr(norm, "_mean")
            else normalized
        )
        error = tip_error_features(raw, self._error_fk, self.tip_error_scale)
        enabled = ((raw[:, 155] < 0.5) & (raw[:, 139] < 0.5)).to(base.dtype)
        encoded = torch.cat((normalized[:, :156], error), -1)
        if hasattr(self, "tip_actor"):
            base = torch.where(enabled[:, None].bool(), self.tip_actor(encoded), base)
        base = self._tip_execution_base(base, enabled, encoded)
        adapter_input = encoded
        if hasattr(self, "servo_action_scale"):
            adapter_input = servo_error_adapter_input(
                encoded, raw, self.servo_action_scale, self.servo_action_offset, 88
            )
        if hasattr(self, "local_direction_features"):
            from dexfly_interface.hoi.benchmark.hand_local_direction import (
                local_fingertip_direction,
            )

            direction = local_fingertip_direction(
                raw[:, :22],
                raw[:, 140:155].reshape(-1, 5, 3),
                self._error_fk,
                self.servo_action_scale,
                self.servo_action_offset,
            )
            adapter_input = torch.cat((adapter_input, direction), -1)
        if hasattr(self, "self_pad_contact_features"):
            adapter_input = torch.cat((adapter_input, raw[:, 156:161]), -1)
        if hasattr(self, "phalanx_contact_features"):
            adapter_input = torch.cat((adapter_input, raw[:, 156:201]), -1)
        if hasattr(self, "command_velocity_features") or hasattr(
            self, "measured_tip_acceleration_features"
        ):
            adapter_input = torch.cat((adapter_input, raw[:, 156:171]), -1)
        if hasattr(self, "tip_velocity_scale"):
            adapter_input = torch.cat(
                (
                    adapter_input,
                    measured_tip_velocity_features(raw, self._error_fk, self.tip_velocity_scale),
                ),
                -1,
            )
        correction = self.tip_adapter(adapter_input)
        if hasattr(self, "servo_error_skip_gain"):
            correction = correction + servo_error_action_skip(
                raw, self.servo_action_scale, self.servo_action_offset, self.servo_error_skip_gain
            )
        return base + enabled[:, None] * correction

    def _tip_execution_base(self, base, enabled, encoded=None):
        return base


class SharedTeacherBoundedTipActorCritic(SharedTeacherTipAdaptedActorCritic):
    """Explore around the executed tip base; retain the ordinary Gaussian density."""

    def __init__(
        self,
        *args,
        contact_adapter=False,
        contact_joint_adapter=False,
        contact_servo_error_features=False,
        tip_execution_reference=False,
        tip_execution_reference_width=None,
        hold_adapter=False,
        hold_error_scale=0.01,
        hold_velocity_scale=0.03,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.register_buffer("bounded_tip_base", torch.tensor(True))
        if tip_execution_reference:
            if (
                hasattr(self, "self_pad_contact_features")
                or hasattr(self, "phalanx_contact_features")
                or (
                    hasattr(self, "command_velocity_features")
                    or hasattr(self, "measured_tip_acceleration_features")
                )
            ) and tip_execution_reference_width is None:
                tip_execution_reference_width = self.tip_adapter[0].out_features
            self.tip_execution_reference = copy.deepcopy(self.tip_adapter)
            if hasattr(self, "local_direction_features") and tip_execution_reference_width is None:
                tip_execution_reference_width = self.tip_adapter[0].out_features
            if tip_execution_reference_width is not None:
                width = tip_execution_reference_width
                self.tip_execution_reference = torch.nn.Sequential(
                    torch.nn.Linear(171, width),
                    torch.nn.ELU(),
                    torch.nn.Linear(width, width),
                    torch.nn.ELU(),
                    torch.nn.Linear(width, 22),
                )
            for parameter in self.tip_execution_reference.parameters():
                parameter.requires_grad_(False)
        if contact_servo_error_features:
            if not contact_adapter or not hasattr(self, "servo_action_scale"):
                raise ValueError(
                    "contact servo features require contact adapter and actuator mapping"
                )
            self.register_buffer("contact_servo_error_features", torch.tensor(True))
        if contact_adapter:
            self.contact_adapter = torch.nn.Sequential(
                torch.nn.Linear(193 if contact_servo_error_features else 171, 128),
                torch.nn.ELU(),
                torch.nn.Linear(128, 128),
                torch.nn.ELU(),
                torch.nn.Linear(128, 22),
            )
            torch.nn.init.zeros_(self.contact_adapter[-1].weight)
            torch.nn.init.zeros_(self.contact_adapter[-1].bias)
            for parameter in self.tip_adapter.parameters():
                parameter.requires_grad_(False)
            if hasattr(self, "servo_error_skip_gain"):
                self.servo_error_skip_gain.requires_grad_(False)
            (self.std if self.noise_std_type == "scalar" else self.log_std).requires_grad_(False)

        if contact_joint_adapter:
            if not contact_adapter:
                raise ValueError("Joint contact correction requires the shared contact adapter")
            self.contact_joint_adapter = torch.nn.Sequential(
                torch.nn.Linear(171, 128),
                torch.nn.ELU(),
                torch.nn.Linear(128, 128),
                torch.nn.ELU(),
                torch.nn.Linear(128, 22),
            )
            torch.nn.init.zeros_(self.contact_joint_adapter[-1].weight)
            torch.nn.init.zeros_(self.contact_joint_adapter[-1].bias)
            for parameter in self.contact_adapter.parameters():
                parameter.requires_grad_(False)

        if hold_adapter:
            if not 0 < hold_error_scale < float("inf") or not 0 < hold_velocity_scale < float(
                "inf"
            ):
                raise ValueError("holding scales must be finite and positive")
            self.register_buffer("hold_error_scale", torch.tensor(float(hold_error_scale)))
            self.register_buffer("hold_velocity_scale", torch.tensor(float(hold_velocity_scale)))
            self.hold_adapter = torch.nn.Sequential(
                torch.nn.Linear(171, 128),
                torch.nn.ELU(),
                torch.nn.Linear(128, 128),
                torch.nn.ELU(),
                torch.nn.Linear(128, 22),
            )
            torch.nn.init.zeros_(self.hold_adapter[-1].weight)
            torch.nn.init.zeros_(self.hold_adapter[-1].bias)
            for name, parameter in self.named_parameters():
                if not name.startswith(("hold_adapter.", "critic.")):
                    parameter.requires_grad_(False)

    def _mean_action(self, normalized):
        result = super()._mean_action(normalized)
        if hasattr(self, "hold_adapter"):
            norm = self.actor_obs_normalizer
            raw = (
                normalized * (norm._std + norm.eps) + norm._mean
                if hasattr(norm, "_mean")
                else normalized
            )
            encoded = torch.cat(
                (
                    normalized[:, :156],
                    tip_error_features(raw, self._error_fk, self.tip_error_scale),
                ),
                -1,
            )
            weight = holding_correction_weight(
                raw, self._error_fk, self.hold_error_scale, self.hold_velocity_scale
            )
            result = result + weight[:, None] * self.hold_adapter(encoded)
        if not hasattr(self, "contact_adapter"):
            return result
        norm = self.actor_obs_normalizer
        raw = (
            normalized * (norm._std + norm.eps) + norm._mean
            if hasattr(norm, "_mean")
            else normalized
        )
        error = tip_error_features(raw, self._error_fk, self.tip_error_scale)
        encoded = torch.cat((normalized[:, :156], error), dim=-1)
        if hasattr(self, "contact_servo_error_features"):
            servo_error = (
                raw[:, 44:66].clamp(-1, 1) * self.servo_action_scale
                + self.servo_action_offset
                - raw[:, :22]
            ) / 0.1
            encoded = torch.cat((encoded, servo_error), dim=-1)
        correction = self.contact_adapter(encoded)
        result = result + (raw[:, 139] > 0.5).to(result.dtype)[:, None] * correction
        if hasattr(self, "contact_joint_adapter"):
            joint_contact = (raw[:, 139] > 0.5) & (raw[:, 155] > 0.5)
            result = result + joint_contact.to(result.dtype)[:, None] * self.contact_joint_adapter(
                torch.cat((normalized[:, :156], error), -1)
            )
        return result

    def _tip_execution_base(self, base, enabled, encoded=None):
        bounded = base.clamp(-1, 1)
        if hasattr(self, "tip_execution_reference"):
            bounded = (bounded + self.tip_execution_reference(encoded)).clamp(-1, 1)
        return torch.where(enabled[:, None].bool(), bounded, base)
