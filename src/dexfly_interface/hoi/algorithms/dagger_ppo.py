"""PPO with an annealed DAgger imitation term.

Optimises

    L = lambda * L_PPO + (1 - lambda) * L_D

where ``L_D`` is an imitation loss between the actor's mean action and a frozen
dense-reference teacher's action, evaluated on the states the *student* visited.
``lambda`` is raised from ``lambda_start`` to ``lambda_end`` over training, so
the policy is held near the teacher early and handed to RL as it improves.

Why this is DAgger and not offline BC: PPO already collects on-policy rollouts
with the student acting, and the teacher is queried on exactly those states. The
imitation term therefore corrects the student on its own state distribution,
which is the property DAgger buys over behaviour cloning.

The teacher is queried through the environment's ``teacher`` observation group.
That group is dense-reference (939-D on Goal-v0, matching Track-v0's policy
group); it never reaches the student, whose ``policy`` group stays sparse-goal
only. Keeping a reference inside the teacher query alone is the boundary the
distillation plan allows.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.algorithms import PPO


def applied_action_prediction(prediction, limit=1.0):
    """Match executed controls while keeping a gradient for wrong saturation."""
    return prediction + (prediction.clamp(-limit, limit) - prediction).detach()


class _FrozenTeacher(nn.Module):
    """Actor MLP plus its observation normalizer, restored from a checkpoint.

    Rebuilt from the checkpoint's own tensor shapes rather than from a config, so
    a teacher trained with a different hidden size still loads. Kept in eval mode
    with gradients disabled; it is a label source, never a trained module.
    """

    def __init__(
        self,
        checkpoint_path: str | None,
        device: str,
        activation: type[nn.Module] = nn.ELU,
        norm_eps: float = 1e-2,
        state_dict=None,
        normalizer_roundtrip=False,
    ):
        super().__init__()
        if state_dict is None:
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            state = ckpt.get("model_state_dict", ckpt)
        else:
            state = state_dict

        weights = sorted(
            (int(k.split(".")[1]), v)
            for k, v in state.items()
            if k.startswith("actor.") and k.endswith(".weight")
        )
        if not weights:
            raise ValueError(
                f"{checkpoint_path} has no 'actor.*' parameters; is it a PPO checkpoint?"
            )

        layers: list[nn.Module] = []
        for i, (_idx, w) in enumerate(weights):
            layers.append(nn.Linear(w.shape[1], w.shape[0]))
            if i < len(weights) - 1:
                layers.append(activation())
        self.actor = nn.Sequential(*layers)
        self.obs_dim = weights[0][1].shape[1]
        self.action_dim = weights[-1][1].shape[0]
        self._error_fk = None
        if "tip_error_scale" in state:
            raw_width = (
                171
                if (
                    "command_velocity_features" in state
                    or "measured_tip_acceleration_features" in state
                )
                else (
                    201
                    if "phalanx_contact_features" in state
                    else (161 if "self_pad_contact_features" in state else 156)
                )
            )
            if self.obs_dim != 171 or state["actor_obs_normalizer._mean"].shape[-1] != raw_width:
                raise ValueError("state-conditioned teacher requires public156 and actor171")
            self.obs_dim = raw_width
            self.register_buffer("_tip_error_scale", state["tip_error_scale"])

        actor_state = {
            k.removeprefix("actor."): v for k, v in state.items() if k.startswith("actor.")
        }
        self.actor.load_state_dict(actor_state)
        for key in (
            "servo_action_scale",
            "servo_action_offset",
            "local_direction_features",
            "contact_servo_error_features",
            "self_pad_contact_features",
            "phalanx_contact_features",
            "command_velocity_features",
            "measured_tip_acceleration_features",
            "servo_error_skip",
            "servo_error_skip_gain",
            "tip_velocity_scale",
        ):
            if key in state:
                self.register_buffer(key, state[key])
        if "bounded_tip_base" in state:
            self.register_buffer("bounded_tip_base", state["bounded_tip_base"])
        tip_actor_weights = sorted(
            (int(k.split(".")[1]), v)
            for k, v in state.items()
            if k.startswith("tip_actor.") and k.endswith(".weight")
        )
        if tip_actor_weights:
            layers = []
            for i, (_, weight) in enumerate(tip_actor_weights):
                layers.append(nn.Linear(weight.shape[1], weight.shape[0]))
                if i < len(tip_actor_weights) - 1:
                    layers.append(activation())
            self.tip_actor = nn.Sequential(*layers)
            self.tip_actor.load_state_dict(
                {
                    k.removeprefix("tip_actor."): v
                    for k, v in state.items()
                    if k.startswith("tip_actor.")
                }
            )
        adapter_weights = sorted(
            (int(k.split(".")[1]), v)
            for k, v in state.items()
            if k.startswith("tip_adapter.") and k.endswith(".weight")
        )
        if adapter_weights:
            layers = []
            for i, (_, weight) in enumerate(adapter_weights):
                layers.append(nn.Linear(weight.shape[1], weight.shape[0]))
                if i < len(adapter_weights) - 1:
                    layers.append(activation())
            self.tip_adapter = nn.Sequential(*layers)
            self.tip_adapter.load_state_dict(
                {
                    k.removeprefix("tip_adapter."): v
                    for k, v in state.items()
                    if k.startswith("tip_adapter.")
                }
            )
        reference_weights = sorted(
            (int(k.split(".")[1]), v)
            for k, v in state.items()
            if k.startswith("tip_execution_reference.") and k.endswith(".weight")
        )
        if reference_weights:
            layers = []
            for i, (_, weight) in enumerate(reference_weights):
                layers.append(nn.Linear(weight.shape[1], weight.shape[0]))
                if i < len(reference_weights) - 1:
                    layers.append(activation())
            self.tip_execution_reference = nn.Sequential(*layers)
            self.tip_execution_reference.load_state_dict(
                {
                    k.removeprefix("tip_execution_reference."): v
                    for k, v in state.items()
                    if k.startswith("tip_execution_reference.")
                }
            )
        hold_weights = sorted(
            (int(k.split(".")[1]), v)
            for k, v in state.items()
            if k.startswith("hold_adapter.") and k.endswith(".weight")
        )
        if hold_weights:
            layers = []
            for i, (_, weight) in enumerate(hold_weights):
                layers.append(nn.Linear(weight.shape[1], weight.shape[0]))
                if i < len(hold_weights) - 1:
                    layers.append(nn.ELU())
            self.hold_adapter = nn.Sequential(*layers)
            self.hold_adapter.load_state_dict(
                {
                    k.removeprefix("hold_adapter."): v
                    for k, v in state.items()
                    if k.startswith("hold_adapter.")
                }
            )
            for key in ("hold_error_scale", "hold_velocity_scale"):
                self.register_buffer(key, state[key])
        contact_weights = sorted(
            (int(k.split(".")[1]), v)
            for k, v in state.items()
            if k.startswith("contact_adapter.") and k.endswith(".weight")
        )
        if contact_weights:
            layers = []
            for i, (_, weight) in enumerate(contact_weights):
                layers.append(nn.Linear(weight.shape[1], weight.shape[0]))
                if i < len(contact_weights) - 1:
                    layers.append(activation())
            self.contact_adapter = nn.Sequential(*layers)
            self.contact_adapter.load_state_dict(
                {
                    k.removeprefix("contact_adapter."): v
                    for k, v in state.items()
                    if k.startswith("contact_adapter.")
                }
            )

        joint_weights = sorted(
            (int(k.split(".")[1]), v)
            for k, v in state.items()
            if k.startswith("contact_joint_adapter.") and k.endswith(".weight")
        )
        if joint_weights:
            layers = []
            for i, (_, weight) in enumerate(joint_weights):
                layers.append(nn.Linear(weight.shape[1], weight.shape[0]))
                if i < len(joint_weights) - 1:
                    layers.append(activation())
            self.contact_joint_adapter = nn.Sequential(*layers)
            self.contact_joint_adapter.load_state_dict(
                {
                    k.removeprefix("contact_joint_adapter."): v
                    for k, v in state.items()
                    if k.startswith("contact_joint_adapter.")
                }
            )

        # The teacher was trained with observation normalization; skipping it
        # would feed raw-scale inputs to a network fitted on whitened ones and
        # produce silently wrong labels.
        self.register_buffer(
            "_mean", state.get("actor_obs_normalizer._mean", torch.zeros(1, self.obs_dim))
        )
        self.register_buffer(
            "_std", state.get("actor_obs_normalizer._std", torch.ones(1, self.obs_dim))
        )
        self._has_norm = "actor_obs_normalizer._mean" in state
        # rsl_rl's EmpiricalNormalization divides by (std + eps), not by std
        # (normalization.py:48, eps=1e-2). Reproducing that exactly matters twice
        # over: it is the transform the teacher was trained under, and this
        # checkpoint's std contains 13 exact zeros — observation dimensions that
        # never varied during teacher training — so dividing by std alone makes
        # every teacher action NaN, which then propagates into the actor and
        # crashes PPO's sampler with "normal expects all elements of std >= 0".
        if normalizer_roundtrip or "normalizer_roundtrip" in state:
            self.register_buffer("normalizer_roundtrip", torch.tensor(True))
        self._norm_eps = norm_eps
        n_zero = int((self._std == 0).sum())
        if n_zero:
            print(
                f"[DaggerPPO] teacher normalizer has {n_zero} zero-variance dims; "
                f"handled by the +{norm_eps} epsilon"
            )

        self.to(device)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        raw = obs
        if self._has_norm:
            obs = (obs - self._mean) / (self._std + self._norm_eps)
            if hasattr(self, "normalizer_roundtrip"):
                raw = obs * (self._std + self._norm_eps) + self._mean
        if hasattr(self, "_tip_error_scale"):
            from dexfly_interface.hoi.benchmark.hand_fk import HandFK

            from .shared_teacher_error import tip_error_features

            if self._error_fk is None or torch.device(self._error_fk.device) != raw.device:
                self._error_fk = HandFK(raw.device)
            obs = torch.cat(
                (obs[:, :156], tip_error_features(raw, self._error_fk, self._tip_error_scale)),
                dim=-1,
            )
        result = self.actor(obs)
        if hasattr(self, "tip_adapter"):
            enabled = ((raw[:, 155] < 0.5) & (raw[:, 139] < 0.5)).to(result.dtype)
            if hasattr(self, "tip_actor"):
                result = torch.where(enabled[:, None].bool(), self.tip_actor(obs), result)
            if hasattr(self, "bounded_tip_base"):
                result = torch.where(enabled[:, None].bool(), result.clamp(-1, 1), result)
            if hasattr(self, "tip_execution_reference"):
                result = torch.where(
                    enabled[:, None].bool(),
                    (result + self.tip_execution_reference(obs)).clamp(-1, 1),
                    result,
                )
            adapter_input = obs
            if hasattr(self, "servo_action_scale"):
                from .shared_teacher_error import servo_error_adapter_input

                adapter_input = servo_error_adapter_input(
                    obs, raw, self.servo_action_scale, self.servo_action_offset, 88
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
                from .shared_teacher_error import measured_tip_velocity_features

                adapter_input = torch.cat(
                    (
                        adapter_input,
                        measured_tip_velocity_features(
                            raw, self._error_fk, self.tip_velocity_scale
                        ),
                    ),
                    -1,
                )
            correction = self.tip_adapter(adapter_input)
            if hasattr(self, "servo_error_skip_gain"):
                from .shared_teacher_error import servo_error_action_skip

                correction = correction + servo_error_action_skip(
                    raw,
                    self.servo_action_scale,
                    self.servo_action_offset,
                    self.servo_error_skip_gain,
                )
            result = result + enabled[:, None] * correction
        if hasattr(self, "hold_adapter"):
            from .shared_teacher_error import holding_correction_weight

            weight = holding_correction_weight(
                raw, self._error_fk, self.hold_error_scale, self.hold_velocity_scale
            )
            result = result + weight[:, None] * self.hold_adapter(obs)
        if hasattr(self, "contact_adapter"):
            contact_input = obs
            if hasattr(self, "contact_servo_error_features"):
                servo_error = (
                    raw[:, 44:66].clamp(-1, 1) * self.servo_action_scale
                    + self.servo_action_offset
                    - raw[:, :22]
                ) / 0.1
                contact_input = torch.cat((contact_input, servo_error), -1)
            result = result + (raw[:, 139] > 0.5).to(result.dtype)[:, None] * self.contact_adapter(
                contact_input
            )
        if hasattr(self, "contact_joint_adapter"):
            joint_contact = (raw[:, 139] > 0.5) & (raw[:, 155] > 0.5)
            result = result + joint_contact.to(result.dtype)[:, None] * self.contact_joint_adapter(
                obs
            )
        return result


class DaggerPPO(PPO):
    """PPO whose loss is blended with an annealed teacher-imitation term."""

    def __init__(
        self,
        policy,
        *args,
        teacher_checkpoint: str | None = None,
        teacher_obs_group: str = "teacher",
        rollout_beta: float = 0.0,
        rollout_beta_decay: float = 1.0,
        rollout_beta_min: float = 0.0,
        lambda_start: float = 0.0,
        lambda_end: float = 1.0,
        lambda_warmup_iters: int = 2000,
        imitation_loss: str = "mse",
        clip_teacher_actions: float | None = 1.0,
        applied_action_imitation: bool = False,
        actor_context_start: int | None = None,
        actor_context_lr_multiplier: float = 1.0,
        rehearsal_file: str | None = None,
        rehearsal_weight: float = 0.0,
        rehearsal_batch_size: int = 256,
        shared_role_gradient_diagnostics: bool = False,
        imitation_gradient_diagnostics: bool = False,
        critic_only_iterations: int = 0,
        actor_kl_limit: float | None = None,
        **kwargs,
    ):
        super().__init__(policy, *args, **kwargs)
        if actor_kl_limit is not None and not 0 < actor_kl_limit < float("inf"):
            raise ValueError("actor KL limit must be finite and positive")
        self.actor_kl_limit = actor_kl_limit
        # The teacher is only read inside `update()`. Evaluation and play build
        # this algorithm purely to restore the student's weights and never call
        # `update()`, so requiring a checkpoint there forced callers to pass a
        # path they had no use for. Defer the failure to the first training
        # update instead of raising in the constructor.
        self._teacher_checkpoint = teacher_checkpoint or None
        self._teacher: _FrozenTeacher | None = None
        self.teacher_obs_group = teacher_obs_group
        # DAgger's beta: probability that the *teacher* drives the environment
        # instead of the student. 0.0 is DAgger (the student acts, the teacher
        # only labels), which is what every run in this project has used. 1.0
        # makes the rollout distribution the teacher's own, i.e. behaviour
        # cloning. Exposed so the two can be compared without a second
        # algorithm; the imitation loss and everything else is unchanged.
        self.rollout_beta = float(rollout_beta)
        self.rollout_beta_decay = float(rollout_beta_decay)
        self.rollout_beta_min = float(rollout_beta_min)
        self.lambda_start = float(lambda_start)
        self.lambda_end = float(lambda_end)
        self.lambda_warmup_iters = int(lambda_warmup_iters)
        self._loss_fn = {"mse": nn.functional.mse_loss, "l1": nn.functional.l1_loss}[imitation_loss]
        # Imitate the action the environment actually executes, not the actor's
        # raw pre-clip output. Measured on this teacher over 960 real states:
        # 46.5% of action components fall outside [-1, 1] (p99 = 14.7, max 17.1),
        # and MSE(raw, clipped) alone is 23.4 out of a total imitation loss of 33.
        # Without this the term spends most of its gradient matching saturated
        # values that `RslRlVecEnvWrapper` throws away before stepping the env.
        self.clip_teacher_actions = clip_teacher_actions
        self.applied_action_imitation = applied_action_imitation
        if applied_action_imitation and (clip_teacher_actions is None or clip_teacher_actions <= 0):
            raise ValueError("applied-action imitation requires positive action clipping")
        self.actor_context_start = actor_context_start
        self.actor_context_lr_multiplier = actor_context_lr_multiplier
        if actor_context_lr_multiplier <= 0:
            raise ValueError("context learning-rate multiplier must be positive")
        if (
            actor_context_start is not None
            and not 0 < actor_context_start < self.policy.actor[0].in_features
        ):
            raise ValueError("context columns must be inside the first actor layer")
        self._iter = 0
        if critic_only_iterations < 0:
            raise ValueError("critic-only iterations must be nonnegative")
        self.critic_only_iterations = critic_only_iterations
        normalizer = getattr(self.policy, "actor_obs_normalizer", None)
        self._actor_norm_until = getattr(normalizer, "until", None)
        if critic_only_iterations and hasattr(normalizer, "until"):
            normalizer.until = 0
        self.rehearsal_weight = float(rehearsal_weight)
        self.rehearsal_batch_size = int(rehearsal_batch_size)
        self._rehearsal = None
        self.shared_role_gradient_diagnostics = shared_role_gradient_diagnostics
        self.imitation_gradient_diagnostics = imitation_gradient_diagnostics
        self._diagnostic_episode_ends = 0
        self._diagnostic_bootstrap_ends = 0
        if rehearsal_weight < 0 or rehearsal_batch_size <= 0:
            raise ValueError("rehearsal needs nonnegative weight and positive batch size")
        if rehearsal_file:
            self._rehearsal = torch.load(
                rehearsal_file, map_location=self.device, weights_only=True
            )
            observations = self._rehearsal["policy_observations"]
            labels = self._rehearsal["actions"]
            public_width = getattr(
                self.policy, "policy_observation_width", self.policy.actor[0].in_features
            )
            if (
                observations.ndim != 2
                or observations.shape[1] != public_width
                or labels.shape != (len(observations), self.policy.actor[-1].out_features)
            ):
                raise ValueError("rehearsal observation/action shapes differ from the actor")
            if (
                not len(observations)
                or not torch.isfinite(observations).all()
                or not torch.isfinite(labels).all()
            ):
                raise ValueError("rehearsal records must be nonempty and finite")
        elif rehearsal_weight:
            raise ValueError("positive rehearsal weight requires a training record file")
        self.last_imitation_loss = 0.0
        self.last_lambda = self.lambda_start
        if self._teacher_checkpoint is None:
            print("[DaggerPPO] no teacher checkpoint given; inference only (update() will raise)")
        else:
            print(
                f"[DaggerPPO] teacher {self._teacher_checkpoint}\n"
                f"[DaggerPPO]   obs group '{teacher_obs_group}' dim={self.teacher.obs_dim} "
                f"action dim={self.teacher.action_dim}\n"
                f"[DaggerPPO]   lambda {self.lambda_start} -> {self.lambda_end} "
                f"over {self.lambda_warmup_iters} iterations "
                f"(loss = lambda*PPO + (1-lambda)*imitation)"
            )

    @property
    def teacher(self) -> _FrozenTeacher:
        if self._teacher is None:
            if self._teacher_checkpoint is None:
                raise ValueError(
                    "DaggerPPO requires --teacher_checkpoint (or algorithm.teacher_checkpoint) to train"
                )
            self._teacher = _FrozenTeacher(self._teacher_checkpoint, device=str(self.device))
        return self._teacher

    def process_env_step(self, obs, rewards, dones, extras):
        if self.shared_role_gradient_diagnostics:
            self._diagnostic_episode_ends += int(dones.count_nonzero())
            if "time_outs" in extras:
                self._diagnostic_bootstrap_ends += int(extras["time_outs"].count_nonzero())
        return super().process_env_step(obs, rewards, dones, extras)

    @property
    def imitation_weight(self) -> float:
        return 1.0 - self.current_lambda

    @property
    def current_lambda(self) -> float:
        if self._iter < self.critic_only_iterations:
            return 0.0
        if self.lambda_warmup_iters <= 0:
            return self.lambda_end
        t = min((self._iter - self.critic_only_iterations) / self.lambda_warmup_iters, 1.0)
        return self.lambda_start + t * (self.lambda_end - self.lambda_start)

    def act(self, obs):
        """Store the student's transition, but optionally execute the teacher's action.

        This is only sound while the PPO term is switched off. ``PPO.act`` writes
        the student's *sampled* action and its log-prob into the transition
        (ppo.py: ``self.transition.actions = self.policy.act(obs)``), so whenever
        the teacher drives instead, the reward and next state in that transition
        belong to an action PPO did not store. The surrogate then credits the
        student's own sample for the teacher's outcome, and no importance ratio
        corrects it -- the stored log-prob is of the wrong action.

        Pure imitation (``lambda = 0``) is unaffected: the imitation loss is
        evaluated on visited states and does not read the stored action at all,
        which is exactly what ``configs/visual_dagger.yaml`` runs. The guard in
        ``update()`` refuses the overlap rather than letting it train silently.
        """
        actions = super().act(obs)
        if self.rollout_beta <= 0.0:
            return actions
        teacher_actions = self.teacher(obs[self.teacher_obs_group])
        if self.clip_teacher_actions is not None:
            teacher_actions = teacher_actions.clamp(
                -self.clip_teacher_actions, self.clip_teacher_actions
            )
        if self.rollout_beta >= 1.0:
            return teacher_actions
        take_teacher = torch.rand(actions.shape[0], device=actions.device) < self.rollout_beta
        return torch.where(take_teacher[:, None], teacher_actions, actions)

    def _step_optimizer(self):
        # Adam's update is rescaled only in new input columns. Scaling their
        # gradients would be cancelled by Adam's adaptive denominator instead.
        before = None
        if self.actor_context_start is not None and self.actor_context_lr_multiplier != 1:
            weight = self.policy.actor[0].weight[:, self.actor_context_start :]
            before = weight.detach().clone()
        self.optimizer.step()
        if before is not None:
            with torch.no_grad():
                weight.copy_(before + self.actor_context_lr_multiplier * (weight - before))

    def update(self):  # noqa: D102
        """One PPO epoch with the imitation term folded into the same loss.

        This reimplements RSL-RL's ``PPO.update`` minibatch loop rather than
        calling it, because the blend has to happen *inside* the loss:

            loss = lambda * (surrogate + c_v * value - c_e * entropy)
                   + (1 - lambda) * imitation

        Scaling the optimizer's learning rate by ``lambda`` instead — the obvious
        shortcut — does not work: PPO's adaptive-KL schedule rewrites
        ``param_group["lr"]`` inside its own update (ppo.py:116), so the scaling
        is silently discarded, and with Adam a learning-rate factor is not
        equivalent to a loss factor anyway.

        Only the plain feed-forward path is supported. RND, symmetry and
        recurrent policies are rejected rather than silently ignored.
        """
        if getattr(self, "rnd", None) is not None:
            raise NotImplementedError("DaggerPPO does not support RND")
        if getattr(self, "symmetry", None):
            raise NotImplementedError("DaggerPPO does not support symmetry augmentation")
        if self.policy.is_recurrent:
            raise NotImplementedError("DaggerPPO does not support recurrent policies")

        lam = self.current_lambda
        # A teacher-driven rollout and a live PPO term cannot both be on: the
        # stored action is the student's, the executed one was the teacher's, and
        # the surrogate would credit the former for the latter's return. See
        # `act()`. This is reachable from config -- `rollout_beta` defaults to a
        # decay of 1.0 while `lambda` anneals to 1.0 -- so it is refused rather
        # than trained silently.
        if self.rollout_beta > 0.0 and lam > 0.0:
            raise NotImplementedError(
                f"rollout_beta={self.rollout_beta:.3f} and lambda={lam:.3f} are both > 0: the PPO "
                "surrogate would be evaluated on transitions the teacher acted in. Either keep "
                "lambda at 0 while the teacher drives (pure imitation, as configs/visual_dagger.yaml "
                "does), or set rollout_beta_decay/rollout_beta_min so beta reaches 0 before lambda "
                f"leaves 0 (lambda_start={self.lambda_start}, lambda_warmup_iters={self.lambda_warmup_iters})."
            )
        self.last_lambda = lam
        self._iter += 1
        # Hand the rollout over from teacher to student. Decayed here, once per
        # update, rather than inside `act` -- which runs once per environment
        # step and would collapse the schedule by three orders of magnitude.
        if self.rollout_beta_decay != 1.0:
            self.rollout_beta = max(
                self.rollout_beta_min, self.rollout_beta * self.rollout_beta_decay
            )
        imitation_weight = 1.0 - lam

        mean_value_loss = mean_surrogate_loss = mean_imitation_loss = 0.0
        mean_explained_var = 0.0
        mean_rehearsal_loss = 0.0
        count = 0
        role_diagnostics = {}
        update_diagnostics = []
        actor_update_stopped = False
        actor_stopped_batches = 0
        if self.shared_role_gradient_diagnostics:
            role_diagnostics.update(
                completed_episodes=self._diagnostic_episode_ends,
                timeout_bootstrap_episodes=self._diagnostic_bootstrap_ends,
            )
            self._diagnostic_episode_ends = 0
            self._diagnostic_bootstrap_ends = 0

        for (
            obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            _hid,
            _masks,
        ) in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            self.policy.act(obs_batch)
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(obs_batch)
            mu_batch = self.policy.action_mean
            sigma_batch = self.policy.action_std
            entropy_batch = self.policy.entropy

            if self.actor_kl_limit is not None:
                with torch.no_grad():
                    exact_kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch)
                        + (old_sigma_batch.square() + (old_mu_batch - mu_batch).square())
                        / (2 * sigma_batch.square())
                        - 0.5,
                        dim=-1,
                    )
                    if hasattr(self.policy, "fixed_covariance_kl"):
                        exact_kl = self.policy.fixed_covariance_kl(old_mu_batch)
                    actor_update_stopped = actor_update_stopped or bool(
                        exact_kl.mean() > self.actor_kl_limit
                    )

            # Adaptive learning rate on the PPO part, unchanged from upstream.
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    if hasattr(self.policy, "fixed_covariance_kl"):
                        kl = self.policy.fixed_covariance_kl(old_mu_batch)
                    kl_mean = torch.mean(kl)
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif self.desired_kl / 2.0 > kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = param_group.get("fixed_lr", self.learning_rate)

            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
            if self.imitation_gradient_diagnostics:
                if count == 0 and obs_batch["policy"].shape[-1] in (156, 161, 201):
                    with torch.no_grad():
                        from dexfly_interface.hoi.benchmark.hand_fk import HandFK

                        raw = obs_batch["policy"]
                        tips = HandFK(raw.device)(raw[:, :22])
                        worst = (
                            (tips - raw[:, 140:155].reshape(-1, 5, 3)).norm(dim=-1).max(-1).values
                        )
                        tip_role = (raw[:, 155] < 0.5) & (raw[:, 139] < 0.5)
                        for label, selected in [
                            ("tip_within_tolerance", tip_role & (worst <= 0.01)),
                            ("tip_outside_tolerance", tip_role & (worst > 0.01)),
                        ]:
                            if selected.any():
                                adv = advantages_batch[selected]
                                role_diagnostics[label + "_batch_fraction"] = float(
                                    selected.float().mean()
                                )
                                role_diagnostics[label + "_advantage_mean"] = float(adv.mean())
                                role_diagnostics[label + "_positive_advantage_fraction"] = float(
                                    (adv > 0).float().mean()
                                )
                with torch.no_grad():
                    log_ratio = actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch)
                    update_diagnostics.append(
                        (
                            float(((ratio - 1).abs() > self.clip_param).float().mean()),
                            float((surrogate_clipped > surrogate).float().mean()),
                            float((ratio - 1 - log_ratio).mean()),
                        )
                    )
            if self.shared_role_gradient_diagnostics and count == 0:
                public = obs_batch["policy"]
                if public.shape[-1] not in (156, 161):
                    raise ValueError("role diagnostics require shared command fields")
                required = public[:, 155] > 0.5
                parameters = [
                    p
                    for name, p in self.policy.named_parameters()
                    if p.requires_grad
                    and name.startswith(
                        ("actor.", "tip_actor.", "tip_adapter.", "contact_adapter.")
                    )
                ]
                gradients = {}
                for role, selected in (("joint", required), ("tip", ~required)):
                    if selected.any() and parameters:
                        role_loss = torch.max(surrogate, surrogate_clipped)[selected].mean()
                        values = torch.autograd.grad(
                            role_loss, parameters, retain_graph=True, allow_unused=True
                        )
                        gradients[role] = torch.cat(
                            [
                                v.flatten() if v is not None else torch.zeros_like(p).flatten()
                                for p, v in zip(parameters, values, strict=False)
                            ]
                        )
                        role_diagnostics[role + "_ppo_gradient_norm"] = float(
                            gradients[role].norm()
                        )
                        role_diagnostics[role + "_advantage_mean"] = float(
                            advantages_batch[selected].mean()
                        )
                        role_diagnostics[role + "_return_mean"] = float(
                            returns_batch[selected].mean()
                        )
                if len(gradients) == 2:
                    role_diagnostics["joint_tip_ppo_gradient_cosine"] = float(
                        nn.functional.cosine_similarity(gradients["joint"], gradients["tip"], dim=0)
                    )

            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_loss = torch.max(
                    (value_batch - returns_batch).pow(2), (value_clipped - returns_batch).pow(2)
                ).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            # The POLICY-gradient terms are what lambda anneals. The value loss is
            # deliberately left at full weight: scaling it by lambda means the
            # critic receives literally zero gradient while lambda is 0, so by the
            # time RL takes over it is still at initialization and every advantage
            # is noise. That is the "warm start needs a critic warm-up" failure
            # from the planar-push testbed, and the first run reproduced it —
            # value loss climbed 0.16 -> 45 while success fell 0.67 -> 0.56.
            #
            # Annealing the policy terms alone still gives the intended
            # L = lambda*L_PPO_policy + (1-lambda)*L_D handover, and the critic
            # is a strictly auxiliary estimator: it defines no behaviour on its
            # own, so training it early costs nothing.
            policy_loss = surrogate_loss - self.entropy_coef * entropy_batch.mean()

            # DAgger term: the teacher labels the states the student just visited.
            if self.teacher_obs_group not in obs_batch:
                raise KeyError(
                    f"observation group '{self.teacher_obs_group}' is absent from the rollout; "
                    "the task must expose it (Goal-v0 does)."
                )
            teacher_actions = self.teacher(obs_batch[self.teacher_obs_group])
            if self.clip_teacher_actions is not None:
                teacher_actions = teacher_actions.clamp(
                    -self.clip_teacher_actions, self.clip_teacher_actions
                )
            # act_inference is the actor mean: match the teacher's action, not a
            # sample from the student's exploration distribution.
            prediction = self.policy.act_inference(obs_batch)
            if self.applied_action_imitation:
                prediction = applied_action_prediction(prediction, self.clip_teacher_actions)
            imitation_loss = self._loss_fn(prediction, teacher_actions)

            loss = (
                lam * policy_loss
                + self.value_loss_coef * value_loss
                + imitation_weight * imitation_loss
            )
            rehearsal_loss = loss.new_zeros(())
            if self._rehearsal is not None and self.rehearsal_weight:
                sample = torch.randint(
                    len(self._rehearsal["actions"]),
                    (self.rehearsal_batch_size,),
                    device=self.device,
                )
                replay_prediction = self.policy.act_inference(
                    {"policy": self._rehearsal["policy_observations"][sample]}
                )
                if self.applied_action_imitation:
                    replay_prediction = applied_action_prediction(
                        replay_prediction, self.clip_teacher_actions
                    )
                rehearsal_loss = self._loss_fn(
                    replay_prediction, self._rehearsal["actions"][sample]
                )
                loss = loss + self.rehearsal_weight * rehearsal_loss

            if self.imitation_gradient_diagnostics and count == 0:
                parameters = [
                    p
                    for name, p in self.policy.named_parameters()
                    if p.requires_grad
                    and name.startswith(
                        ("actor.", "tip_actor.", "tip_adapter.", "contact_adapter.")
                    )
                ]
                if parameters:
                    gradients = {}
                    for name, term in [
                        ("ppo", lam * policy_loss),
                        ("anchor", imitation_weight * imitation_loss),
                        ("rehearsal", self.rehearsal_weight * rehearsal_loss),
                    ]:
                        values = (
                            torch.autograd.grad(
                                term, parameters, retain_graph=True, allow_unused=True
                            )
                            if term.requires_grad
                            else [None] * len(parameters)
                        )
                        gradients[name] = torch.cat(
                            [
                                v.flatten() if v is not None else torch.zeros_like(p).flatten()
                                for p, v in zip(parameters, values, strict=False)
                            ]
                        )
                        role_diagnostics[name + "_weighted_actor_gradient_norm"] = float(
                            gradients[name].norm()
                        )
                    role_diagnostics["ppo_anchor_actor_gradient_cosine"] = float(
                        nn.functional.cosine_similarity(
                            gradients["ppo"], gradients["anchor"], dim=0
                        )
                    )

            self.optimizer.zero_grad()
            loss.backward()
            if self._iter <= self.critic_only_iterations:
                for name, parameter in self.policy.named_parameters():
                    if name.startswith(
                        ("actor.", "tip_actor.", "contact_adapter.", "tip_adapter.")
                    ) or name in ("std", "log_std", "servo_error_skip_gain"):
                        parameter.grad = None
            if actor_update_stopped:
                for name, parameter in self.policy.named_parameters():
                    if not name.startswith("critic."):
                        parameter.grad = None
                actor_stopped_batches += 1
            if self.imitation_gradient_diagnostics and count == 0:
                # Read actual accumulated gradients, including the critic and all
                # trainable policy branches, before the shared global clipping.
                gradient_groups = {"actor": [], "critic": []}
                for name, parameter in self.policy.named_parameters():
                    if parameter.grad is not None:
                        gradient_groups["critic" if name.startswith("critic.") else "actor"].append(
                            parameter
                        )
                for group, parameters in gradient_groups.items():
                    norm = (
                        torch.stack([p.grad.detach().norm() for p in parameters]).norm()
                        if parameters
                        else loss.new_zeros(())
                    )
                    role_diagnostics[group + "_gradient_norm_before_clip"] = float(norm)
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            if self.imitation_gradient_diagnostics and count == 0:
                for group, parameters in gradient_groups.items():
                    norm = (
                        torch.stack([p.grad.detach().norm() for p in parameters]).norm()
                        if parameters
                        else loss.new_zeros(())
                    )
                    role_diagnostics[group + "_gradient_norm_after_clip"] = float(norm)
            self._step_optimizer()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_imitation_loss += imitation_loss.item()
            mean_rehearsal_loss += rehearsal_loss.item()
            # Explained variance answers what raw value loss cannot: whether the
            # critic is actually informative. Value loss grows with the scale of
            # the returns, so a large number alone proves nothing; EV near 1 means
            # a useful critic, near 0 (or below) means advantages are noise.
            with torch.inference_mode():
                var_y = returns_batch.var()
                mean_explained_var += float(
                    1.0 - (returns_batch - value_batch).var() / var_y if var_y > 0 else 0.0
                )
            count += 1

        if update_diagnostics:
            for index, name in enumerate(
                ("ratio_clip_fraction", "surrogate_clip_fraction", "sample_approx_kl")
            ):
                values = [row[index] for row in update_diagnostics]
                role_diagnostics[name + "_mean"] = sum(values) / len(values)
                role_diagnostics[name + "_last"] = values[-1]
        count = max(count, 1)
        self.storage.clear()
        if self.critic_only_iterations and self._iter >= self.critic_only_iterations:
            normalizer = getattr(self.policy, "actor_obs_normalizer", None)
            if hasattr(normalizer, "until"):
                normalizer.until = self._actor_norm_until
        if self.actor_kl_limit is not None:
            role_diagnostics["actor_kl_stopped_batch_fraction"] = actor_stopped_batches / count
        self.last_imitation_loss = mean_imitation_loss / count
        return {
            **role_diagnostics,
            "value_function": mean_value_loss / count,
            "surrogate": mean_surrogate_loss / count,
            "imitation": self.last_imitation_loss,
            "dagger_lambda": lam,
            "explained_variance": mean_explained_var / count,
            "rehearsal": mean_rehearsal_loss / count,
        }
