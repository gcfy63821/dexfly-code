"""Public reference features and shared-teacher initialization for students."""

import copy

import torch
from rsl_rl.modules import ActorCritic
from torch.distributions import Normal

from dexfly_interface.hoi.benchmark.hand_contact_context import (
    CONTACT_BODIES,
    PAD_BODIES,
)

from .dagger_ppo import _FrozenTeacher


def reference_feature_size(kind):
    if kind is None:
        return 0
    return {"joint_goal_fingertips": 15, "compiled_joint_seed": 22}[kind]


def reference_features(public, kind, fk, geometry=None, compiler=None, scale=None, offset=None):
    if kind == "joint_goal_fingertips":
        if public.shape[1] != 119:
            raise ValueError("joint reference features require public119")
        return fk(public[:, 66:88]).flatten(1)
    if (
        kind != "compiled_joint_seed"
        or public.shape[1] != 112
        or geometry is None
        or compiler is None
    ):
        raise ValueError("tip reference features require public112 and a geometry encoder")
    tips = public[:, 66:81].reshape(-1, 5, 3)
    seed = geometry(public[:, :81]).clamp(-1, 1) * scale + offset
    return compiler(seed, tips)


def embedded_preserved_teacher_state(state):
    prefix = "preserved_teacher."
    result = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
    if not result:
        return None
    for old, new in [
        ("_mean", "actor_obs_normalizer._mean"),
        ("_std", "actor_obs_normalizer._std"),
        ("_tip_error_scale", "tip_error_scale"),
    ]:
        if old in result:
            result[new] = result.pop(old)
    return result


def pure_tip_teacher_observation(public, interface="fingertips"):
    if public.ndim != 2 or public.shape[1] not in (134, 139):
        raise ValueError("Pure teacher reconstruction requires compiled public134 or public139")
    if interface == "joint_position":
        raw = torch.cat(
            (
                public[:, :88],
                public.new_zeros(len(public), 52),
                public[:, 119:134],
                public.new_ones(len(public), 1),
            ),
            -1,
        )
    elif interface == "fingertips":
        raw = torch.cat(
            (
                public[:, :66],
                public[:, 112:134],
                public.new_zeros(len(public), 52),
                public[:, 66:81],
                public.new_zeros(len(public), 1),
            ),
            -1,
        )
    else:
        raise ValueError("unknown pure reference interface")
    return torch.cat((raw, public[:, 134:139]), -1) if public.shape[1] == 139 else raw


class DerivedReferenceActorCritic(ActorCritic):
    """The actor consumes public fields plus derived FK/IK reference features."""

    policy_observation_width = 134

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions,
        geometry_checkpoint=None,
        geometry_state=None,
        tip_error_scale=None,
        reference_interface=None,
        reference_tip_adapter=False,
        reference_bounded_tip_base=False,
        reference_tip_execution_reference=False,
        reference_tip_adapter_width=128,
        reference_tip_execution_reference_width=None,
        preserved_teacher_checkpoint=None,
        preserved_teacher_state=None,
        preserved_teacher_normalizer_roundtrip=False,
        self_pad_contact_features=False,
        local_direction_features=False,
        servo_error_features=False,
        reference_servo_error_skip=False,
        servo_action_scale=None,
        servo_action_offset=None,
        **kwargs,
    ):
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        self.reference_interface = reference_interface or (
            "fingertips"
            if geometry_checkpoint is not None or geometry_state is not None
            else "joint_position"
        )
        if self.reference_interface not in ("joint_position", "fingertips"):
            raise ValueError("unknown reference interface")
        if servo_error_features:
            if (
                self.reference_interface != "fingertips"
                or servo_action_scale is None
                or servo_action_offset is None
                or len(servo_action_scale) != 22
                or len(servo_action_offset) != 22
            ):
                raise ValueError(
                    "servo features require tip interface and 22 actuator scales/offsets"
                )
            self.register_buffer("servo_action_scale", torch.tensor(servo_action_scale))
            self.register_buffer("servo_action_offset", torch.tensor(servo_action_offset))
        if reference_servo_error_skip:
            if not servo_error_features or (self.servo_action_scale <= 0).any():
                raise ValueError(
                    "reference servo skip requires positive actuator scales and tip servo features"
                )
            self.reference_servo_error_skip_gain = torch.nn.Parameter(
                torch.zeros(22), requires_grad=False
            )
        if local_direction_features:
            if not servo_error_features:
                raise ValueError("local direction needs fingertip servo features")
            self.register_buffer("local_direction_features", torch.tensor(True))
        if preserved_teacher_checkpoint is not None or preserved_teacher_state is not None:
            with torch.random.fork_rng(devices=[]):
                self.preserved_teacher = _FrozenTeacher(
                    preserved_teacher_checkpoint,
                    "cpu",
                    state_dict=preserved_teacher_state,
                    normalizer_roundtrip=preserved_teacher_normalizer_roundtrip,
                )
        if self_pad_contact_features:
            self.register_buffer("self_pad_contact_features", torch.tensor(True))
            self.policy_observation_width = 139
        self._reference_error_fk = None
        if tip_error_scale is not None:
            if tip_error_scale <= 0 or self.actor[0].in_features != (
                139 if self_pad_contact_features else 134
            ):
                raise ValueError("reference error features require public134 and positive scale")
            first = self.actor[0]
            expanded = torch.nn.Linear(149, first.out_features)
            with torch.no_grad():
                expanded.weight.zero_()
                expanded.weight[:, :134].copy_(first.weight[:, :134])
                expanded.bias.copy_(first.bias)
            self.actor[0] = expanded
            self.register_buffer("reference_tip_error_scale", torch.tensor(float(tip_error_scale)))
        if reference_tip_adapter:
            if self.reference_interface != "fingertips" or tip_error_scale is None:
                raise ValueError("reference tip correction requires fingertip error features")
            width = reference_tip_adapter_width
            self.reference_tip_adapter = torch.nn.Sequential(
                torch.nn.Linear(
                    (171 if local_direction_features else 149)
                    + (5 if self_pad_contact_features else 0),
                    width,
                ),
                torch.nn.ELU(),
                torch.nn.Linear(width, width),
                torch.nn.ELU(),
                torch.nn.Linear(width, 22),
            )
            for parameter in self.reference_tip_adapter.parameters():
                parameter.requires_grad_(False)
        if reference_bounded_tip_base:
            if not reference_tip_adapter:
                raise ValueError("bounded reference base requires the tip correction")
            self.register_buffer("reference_bounded_tip_base", torch.tensor(True))
        if reference_tip_execution_reference:
            if self_pad_contact_features and reference_tip_execution_reference_width is None:
                reference_tip_execution_reference_width = reference_tip_adapter_width
            if not reference_bounded_tip_base:
                raise ValueError("execution reference requires the bounded tip student")
            import copy

            self.reference_tip_execution_reference = copy.deepcopy(self.reference_tip_adapter)
            if local_direction_features and reference_tip_execution_reference_width is None:
                reference_tip_execution_reference_width = reference_tip_adapter_width
            if reference_tip_execution_reference_width is not None:
                width = reference_tip_execution_reference_width
                self.reference_tip_execution_reference = torch.nn.Sequential(
                    torch.nn.Linear(149, width),
                    torch.nn.ELU(),
                    torch.nn.Linear(width, width),
                    torch.nn.ELU(),
                    torch.nn.Linear(width, 22),
                )
        if geometry_checkpoint is not None or geometry_state is not None:
            self.geometry_prior = _FrozenTeacher(
                geometry_checkpoint, "cpu", state_dict=geometry_state
            )
            if self.geometry_prior.obs_dim != 81 or self.geometry_prior.action_dim != 22:
                raise ValueError("reference geometry requires observation81/action22")

    def _reference_actor_input(self, normalized):
        if not hasattr(self, "reference_tip_error_scale"):
            return normalized
        norm = self.actor_obs_normalizer
        raw = (
            normalized * (norm._std + norm.eps) + norm._mean
            if hasattr(norm, "_mean")
            else normalized
        )
        if (
            self._reference_error_fk is None
            or torch.device(self._reference_error_fk.device) != raw.device
        ):
            from dexfly_interface.hoi.benchmark.hand_fk import HandFK

            self._reference_error_fk = HandFK(raw.device)
        desired = raw[:, 66:81] if self.reference_interface == "fingertips" else raw[:, 119:134]
        error = (
            desired - self._reference_error_fk(raw[:, :22]).flatten(1)
        ) / self.reference_tip_error_scale
        return torch.cat((normalized[:, :134], error), -1)

    def _reference_mean_action(self, normalized):
        encoded = self._reference_actor_input(normalized)
        base = self.actor(encoded)
        if hasattr(self, "reference_tip_adapter"):
            norm = self.actor_obs_normalizer
            raw = (
                normalized * (norm._std + norm.eps) + norm._mean
                if hasattr(norm, "_mean")
                else normalized
            )
            enabled = raw[:, 111] < 0.5
            if hasattr(self, "reference_bounded_tip_base"):
                base = torch.where(enabled[:, None], base.clamp(-1, 1), base)
            if hasattr(self, "reference_tip_execution_reference"):
                base = torch.where(
                    enabled[:, None],
                    (base + self.reference_tip_execution_reference(encoded)).clamp(-1, 1),
                    base,
                )
            adapter_input = encoded
            if hasattr(self, "servo_action_scale"):
                from .shared_teacher_error import servo_error_adapter_input

                adapter_input = servo_error_adapter_input(
                    encoded, raw, self.servo_action_scale, self.servo_action_offset, 81
                )
            if hasattr(self, "local_direction_features"):
                from dexfly_interface.hoi.benchmark.hand_local_direction import (
                    local_fingertip_direction,
                )

                direction = local_fingertip_direction(
                    raw[:, :22],
                    raw[:, 66:81].reshape(-1, 5, 3),
                    self._reference_error_fk,
                    self.servo_action_scale,
                    self.servo_action_offset,
                )
                adapter_input = torch.cat((adapter_input, direction), -1)
            if hasattr(self, "self_pad_contact_features"):
                adapter_input = torch.cat((adapter_input, raw[:, 134:139]), -1)
            correction = self.reference_tip_adapter(adapter_input)
            if hasattr(self, "reference_servo_error_skip_gain"):
                from .shared_teacher_error import servo_error_action_skip

                correction = correction + servo_error_action_skip(
                    raw,
                    self.servo_action_scale,
                    self.servo_action_offset,
                    self.reference_servo_error_skip_gain,
                )
            base = base + enabled.to(base.dtype)[:, None] * correction
        return base

    def update_distribution(self, obs):
        if not hasattr(self, "reference_tip_error_scale"):
            return super().update_distribution(obs)
        mean = self._reference_mean_action(obs)
        std = (self.std if self.noise_std_type == "scalar" else self.log_std.exp()).expand_as(mean)
        self.distribution = Normal(mean, std)

    def _preserve_pure_inference(self, raw, action):
        if not hasattr(self, "preserved_teacher"):
            return action
        presence_index = 111 if self.reference_interface == "fingertips" else 118
        pure = raw[:, presence_index] < 0.5
        if not pure.any():
            return action
        preserved = self.preserved_teacher(
            pure_tip_teacher_observation(raw, self.reference_interface)
        )
        return torch.where(pure[:, None], preserved, action)

    def act_inference(self, obs):
        if not hasattr(self, "reference_tip_error_scale"):
            return super().act_inference(obs)
        raw = self.get_actor_obs(obs)
        return self._preserve_pure_inference(
            raw, self._reference_mean_action(self.actor_obs_normalizer(raw))
        )


class ContactAdaptedReferenceActorCritic(DerivedReferenceActorCritic):
    """Preserve the projected executor; learn contact corrections from public inputs."""

    def __init__(
        self, *args, contact_adapter_hidden_dims=(128, 128), contact_joint_adapter=False, **kwargs
    ):
        super().__init__(*args, **kwargs)
        for parameter in self.actor.parameters():
            parameter.requires_grad_(False)
        if hasattr(self.actor_obs_normalizer, "until"):
            self.actor_obs_normalizer.until = 0
        layers = []
        width = self.actor[0].in_features
        for hidden in contact_adapter_hidden_dims:
            layers.extend((torch.nn.Linear(width, hidden), torch.nn.ELU()))
            width = hidden
        layers.append(torch.nn.Linear(width, 22))
        self.contact_adapter = torch.nn.Sequential(*layers)
        torch.nn.init.zeros_(self.contact_adapter[-1].weight)
        torch.nn.init.zeros_(self.contact_adapter[-1].bias)

        if contact_joint_adapter:
            if self.reference_interface != "joint_position":
                raise ValueError("Joint contact student correction requires Joint interface")
            self.contact_joint_adapter = copy.deepcopy(self.contact_adapter)

    def _adapted_mean_action(self, normalized):
        encoded = self._reference_actor_input(normalized)
        norm = self.actor_obs_normalizer
        raw = (
            normalized * (norm._std + norm.eps) + norm._mean
            if hasattr(norm, "_mean")
            else normalized
        )
        presence_index = 111 if self.reference_interface == "fingertips" else 118
        presence = (raw[:, presence_index] > 0.5).to(encoded.dtype)[:, None]
        result = self._reference_mean_action(normalized) + presence * self.contact_adapter(encoded)
        if hasattr(self, "contact_joint_adapter"):
            result = result + presence * self.contact_joint_adapter(encoded)
        return result

    def update_distribution(self, obs):
        mean = self._adapted_mean_action(obs)
        std = (self.std if self.noise_std_type == "scalar" else self.log_std.exp()).expand_as(mean)
        self.distribution = Normal(mean, std)

    def act_inference(self, obs):
        raw = self.get_actor_obs(obs)
        return self._preserve_pure_inference(
            raw, self._adapted_mean_action(self.actor_obs_normalizer(raw))
        )


def project_shared_teacher(teacher, student, interface):
    """Initialize a public134 actor, absorbing missing forces and the fixed role.

    Pure-hand context is zero, so this preserves the teacher's pure-hand policy.
    Contact supervision subsequently trains the student on its observable pads.
    """
    context = (
        list(range(88, 113)) + [113 + CONTACT_BODIES.index(name) for name in PAD_BODIES] + [139]
    )
    if interface == "joint_position":
        indices = list(range(88)) + context + list(range(140, 155))
    elif interface == "fingertips":
        indices = list(range(66)) + list(range(140, 155)) + context + list(range(66, 88))
    else:
        raise ValueError("unknown student interface")
    first = teacher["actor.0.weight"]
    extra = 15 if first.shape[1] == 171 and "tip_error_scale" in teacher else 0
    if first.shape[1] != 156 + extra or student["actor.0.weight"].shape[1] != 134 + extra:
        raise ValueError(
            "projection requires matching shared teacher/reference student geometry features"
        )
    if extra and not torch.equal(teacher["tip_error_scale"], student["reference_tip_error_scale"]):
        raise ValueError("teacher and student geometry error scales must match")
    if interface == "fingertips" and ("bounded_tip_base" in teacher) != (
        "reference_bounded_tip_base" in student
    ):
        raise ValueError("teacher and student bounded tip execution must match")
    missing = [i for i in range(156) if i not in indices]
    constants = first.new_zeros(156)
    constants[155] = float(interface == "joint_position")
    normalized = (constants - teacher["actor_obs_normalizer._mean"][0, :156]) / (
        teacher["actor_obs_normalizer._std"][0, :156] + 0.01
    )
    for name in student:
        if name == "reference_servo_error_skip_gain":
            student[name] = teacher["servo_error_skip_gain"]
            continue
        if name in (
            "servo_action_scale",
            "servo_action_offset",
            "local_direction_features",
            "self_pad_contact_features",
        ):
            student[name] = teacher[name]
            continue
        if not name.startswith(
            (
                "actor.",
                "actor_obs_normalizer.",
                "reference_tip_adapter.",
                "reference_tip_execution_reference.",
            )
        ):
            continue
        source_name = name.replace("reference_tip_adapter.", "tip_adapter.").replace(
            "reference_tip_execution_reference.", "tip_execution_reference."
        )
        value = teacher[source_name]
        if name in (
            "actor.0.weight",
            "reference_tip_adapter.0.weight",
            "reference_tip_execution_reference.0.weight",
        ):
            student[name] = (
                torch.cat((value[:, indices], value[:, 156:171]), 1) if extra else value[:, indices]
            )
            if name == "reference_tip_adapter.0.weight" and "local_direction_features" in teacher:
                student[name] = torch.cat((student[name], value[:, 171:193]), 1)
            if name == "reference_tip_adapter.0.weight" and "self_pad_contact_features" in teacher:
                student[name] = torch.cat((student[name], value[:, -5:]), 1)
        elif name in (
            "actor.0.bias",
            "reference_tip_adapter.0.bias",
            "reference_tip_execution_reference.0.bias",
        ):
            source_first = teacher[source_name.replace(".bias", ".weight")]
            student[name] = value + source_first[:, missing] @ normalized[missing]
        elif name.startswith("actor_obs_normalizer.") and value.ndim == 2:
            student[name] = (
                value[:, indices + list(range(156, 161))]
                if "self_pad_contact_features" in teacher
                else value[:, indices]
            )
        else:
            student[name] = value
    return student
