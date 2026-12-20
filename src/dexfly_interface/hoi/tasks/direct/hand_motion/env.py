"""Object-free finger tracking with a stationary wrist and real joint servos."""

import json
from pathlib import Path

import numpy as np
import torch
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

from dexfly_interface.hoi.assets import GENERATED_DIR
from dexfly_interface.hoi.benchmark.hand_fk import HandFK
from dexfly_interface.hoi.data.hand_motion import resample_motion
from dexfly_interface.hoi.robots.constants import (
    fingertip_body_names,
    hand_joint_names,
)
from dexfly_interface.hoi.robots.sharpa_floating import (
    sharpa_floating_cfg,
    wrist_joint_names,
)


@configclass
class HandMotionEnvCfg(DirectRLEnvCfg):
    decimation = 4
    episode_length_s = 5.0
    action_space = 22
    observation_space = 88
    state_space = 0
    sim = SimulationCfg(dt=1 / 120, render_interval=4)
    scene = InteractiveSceneCfg(num_envs=64, env_spacing=1.0, replicate_physics=True)
    dataset_root = "/data/system0_hand_commands"
    split = "train"
    hold_s = 1.0
    reset_noise_rad = 0.05
    evaluation = False
    interface = "joint_position"
    tracking_reward_space = "interface"
    shared_teacher_commands = False
    shared_teacher_tip_probability = 0.5
    terminal_constraint_bonus = 0.0
    terminal_hold_success_bonus = 0.0
    critic_time_context = False
    reuse_unchanged_tip_seed = False
    reference_advice_probability = 0.0
    label_shared_teacher_commands = False
    action_mode = "absolute"
    residual_scale_rad = 0.1
    fingertip_distance_penalty = 0.0
    dense_fingertip_reward_weight = 0.0
    tip_self_contact_force_penalty = 0.0
    fingertip_reward_reduction = "mean"
    terminal_sampling = "ceil_endpoint_full_hold"
    privileged_teacher_observations = False
    teacher_context_width = 0
    policy_context_width = 0
    fingertip_error_features = False
    derived_reference_features = None
    teacher_fingertip_compilation = False
    failure_sampling_report = None
    recovery_states_file = None
    recovery_command_probability = 0.0
    feedback_tip_command_probability = 0.0
    random_command_probability = 0.0
    achieved_command_pool = None
    achieved_command_probability = 0.0
    random_initial_pose_probability = 0.0
    command_transition_steps = 15
    command_hold_steps = 30
    joint_error_penalty = 0.0
    servo_smoothness_weight = 0.0
    contact_diagnostics = False
    self_pad_contact_features = False
    phalanx_contact_features = False
    measured_tip_acceleration_features = False
    command_velocity_features = False
    label_self_pad_contact_features = False
    robot_cfg = sharpa_floating_cfg(match_spider=False).replace(
        prim_path="/World/envs/env_.*/Robot"
    )


class HandMotionEnv(DirectRLEnv):
    def __init__(self, cfg, **kwargs):
        if cfg.tracking_reward_space not in ("interface", "joint_position", "fingertips"):
            raise ValueError("unknown tracking reward space")
        self.tip_tracking_reward = (
            cfg.interface if cfg.tracking_reward_space == "interface" else cfg.tracking_reward_space
        ) == "fingertips"
        if cfg.shared_teacher_commands and (
            cfg.interface != "joint_position"
            or cfg.action_mode != "absolute"
            or cfg.policy_context_width != 52
            or cfg.fingertip_error_features
        ):
            raise ValueError("shared teacher uses joint/seed references plus full 52-field context")
        if cfg.action_mode == "residual" and cfg.interface != "joint_position":
            raise ValueError("joint residual actions require an explicit joint command")
        super().__init__(cfg, **kwargs)
        self.fingers, names = self.robot.find_joints(hand_joint_names(), preserve_order=True)
        if names != hand_joint_names():
            raise ValueError("finger joint order differs")
        self.wrist, _ = self.robot.find_joints(wrist_joint_names(), preserve_order=True)
        self.tip_ids, _ = self.robot.find_bodies(fingertip_body_names(), preserve_order=True)
        self.palm_id = self.robot.find_bodies("right_hand_C_MC")[0][0]
        self.fk = HandFK(self.device)
        root = Path(cfg.dataset_root)
        metadata = json.loads((root / "dataset.json").read_text())
        self.keys = json.loads((root / f"{cfg.split}.json").read_text())
        limits = self.robot.data.soft_joint_pos_limits[0, self.fingers].cpu().numpy()
        motions, durations = [], []
        for key in self.keys:
            with np.load(root / metadata["records"][key]["file"]) as data:
                times, q = data["time_s"], data["joint_position_rad"]
                if (
                    not np.isfinite(q).all()
                    or np.any(q < limits[:, 0] - 1e-3)
                    or np.any(q > limits[:, 1] + 1e-3)
                ):
                    raise ValueError(f"{key}: desired joint motion outside robot limits")
                sampled, _, _ = resample_motion(times, q, self.step_dt, cfg.hold_s)
                motions.append(sampled)
                durations.append(len(sampled))
        padded = np.stack(
            [np.pad(q, ((0, max(durations) - len(q)), (0, 0)), mode="edge") for q in motions]
        )
        self.motions = torch.tensor(padded, device=self.device, dtype=torch.float32)
        self.tip_motions = None
        if (
            cfg.interface == "fingertips"
            or self.tip_tracking_reward
            or cfg.shared_teacher_commands
            or cfg.derived_reference_features
        ):
            with torch.no_grad():
                self.tip_motions = torch.cat(
                    [self.fk(chunk) for chunk in self.motions.reshape(-1, 22).split(4096)]
                ).reshape(*self.motions.shape[:2], 5, 3)
        self.lengths = torch.tensor(durations, device=self.device)
        self.motion_ids = torch.arange(self.num_envs, device=self.device) % len(self.keys)
        self.actions = torch.zeros(self.num_envs, 22, device=self.device)
        if not 0 <= cfg.feedback_tip_command_probability <= 1 or (
            cfg.feedback_tip_command_probability
            and (cfg.evaluation or cfg.split != "train" or not cfg.shared_teacher_commands)
        ):
            raise ValueError(
                "Feedback command sampling requires shared teacher training and probability in [0,1]"
            )
        self.feedback_tip_mask = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.joint_command_required = torch.ones(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._shared_reference_cache = None
        self.previous_actions = self.actions.clone()
        limits = self.robot.data.soft_joint_pos_limits[0, self.fingers]
        self.scale = (limits[:, 1] - limits[:, 0]) / 2
        self.offset = limits.mean(dim=-1)
        from dexfly_interface.hoi.data.hand_command_training import (
            CommandMotionSampler,
        )

        self.motion_sampling_weights = None
        if cfg.failure_sampling_report:
            if cfg.evaluation or cfg.split != "train":
                raise ValueError("failure sampling is only for training")
            from dexfly_interface.hoi.data.hand_command_training import (
                train_failure_sampling_weights,
            )

            report = json.loads(Path(cfg.failure_sampling_report).read_text())
            self.motion_sampling_weights = train_failure_sampling_weights(report, self.keys).to(
                self.device
            )
        self.recovery_velocity = None
        self.recovery_previous_action = None
        self.recovery_initial = None
        self.recovery_goals = None
        if cfg.recovery_command_probability:
            if cfg.evaluation or cfg.split != "train" or not cfg.recovery_states_file:
                raise ValueError("Recovery sampling requires training-only measured states")
            if not 0 <= cfg.recovery_command_probability <= cfg.random_command_probability:
                raise ValueError("Recovery tasks must be a subset of generated training commands")
            recovery_path = Path(cfg.recovery_states_file)
            recovery_report = json.loads((recovery_path.parent / "report.json").read_text())
            if recovery_report.get("split") != "train":
                raise ValueError("Recovery states must come from train")
            with np.load(recovery_path) as recovery:
                starts = recovery["initial_joint_position_rad"]
                goals = recovery["target_joint_position_rad"]
                if (
                    starts.shape != goals.shape
                    or starts.ndim != 2
                    or starts.shape[1] != 22
                    or not len(starts)
                ):
                    raise ValueError("Recovery arrays must have matching nonempty (N,22) shapes")
                if (
                    not np.isfinite(starts).all()
                    or not np.isfinite(goals).all()
                    or not set(recovery["sequences"].tolist()).issubset(self.keys)
                ):
                    raise ValueError("Invalid recovery states or non-training sequences")
                from dexfly_interface.hoi.data.hand_command_training import (
                    recovery_dynamic_tensors,
                )

                self.recovery_velocity, self.recovery_previous_action = recovery_dynamic_tensors(
                    recovery, starts, self.device
                )
                if self.recovery_velocity is not None and cfg.action_mode != "absolute":
                    raise ValueError("measured control recovery requires absolute servo actions")
                self.recovery_initial = torch.as_tensor(starts, device=self.device)
                self.recovery_goals = torch.as_tensor(goals, device=self.device)
        self.command_sampler = CommandMotionSampler(self.motions, self.lengths)
        self.generated_commands = self.motions[self.motion_ids].clone()
        self.generated_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.reference_advice_mask = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.initial_pose_pool = self.command_sampler
        if cfg.achieved_command_probability:
            if cfg.evaluation or not cfg.achieved_command_pool:
                raise ValueError("achieved commands require a training pose pool")
            pool = torch.load(
                cfg.achieved_command_pool, map_location=self.device, weights_only=True
            )
            if pool["split"] != "train" or pool["joint_names"] != hand_joint_names():
                raise ValueError(
                    "achieved pose pool requires train split and Sharpa joint ordering"
                )
            # Initial states keep the original sampler; augment only generated goals.
            self.command_sampler = CommandMotionSampler(
                self.motions,
                self.lengths,
                pool["joint_position_rad"],
                cfg.achieved_command_probability,
            )
        if cfg.evaluation and cfg.random_initial_pose_probability > 0:
            # Initial states are drawn from train poses; evaluation goals remain
            # exclusively in cfg.split. This pool is shared by all controllers.
            initial = []
            for key in json.loads((root / "train.json").read_text()):
                with np.load(root / metadata["records"][key]["file"]) as data:
                    initial.append(data["joint_position_rad"])
            self.initial_pose_pool = torch.tensor(
                np.concatenate(initial), device=self.device, dtype=torch.float32
            )
        self.external_target = None
        self.external_tips = None

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.scene.clone_environments(copy_from_source=False)
        self.scene.articulations["robot"] = self.robot
        self.scene.filter_collisions(global_prim_paths=[])
        if (
            self.cfg.contact_diagnostics
            or self.cfg.self_pad_contact_features
            or self.cfg.label_self_pad_contact_features
            or self.cfg.phalanx_contact_features
        ):
            from isaaclab.sensors import ContactSensor, ContactSensorCfg

            self.contact_sensor = ContactSensor(
                ContactSensorCfg(prim_path="/World/envs/env_.*/Robot/right_.*", history_length=1)
            )
            self.scene.sensors["hand_contacts"] = self.contact_sensor

    def target(self):
        if self.external_target is not None:
            return self.external_target
        steps = self.episode_length_buf.clamp(max=self.motions.shape[1] - 1)
        original = self.motions[self.motion_ids, steps]
        generated = self.generated_commands[torch.arange(self.num_envs, device=self.device), steps]
        return torch.where(self.generated_mask[:, None], generated, original)

    def effective_lengths(self):
        return torch.where(
            self.generated_mask, self.generated_commands.shape[1], self.lengths[self.motion_ids]
        )

    def set_command(self, joint_position_rad):
        command = torch.as_tensor(joint_position_rad, device=self.device, dtype=torch.float32)
        if command.shape != (self.num_envs, 22) or not torch.isfinite(command).all():
            raise ValueError("joint command requires finite shape (num_envs, 22)")
        self.external_target = command.clone()
        self._shared_reference_cache = None

    def fingertip_target(self):
        if self.external_tips is not None:
            return self.external_tips
        if (
            self.tip_motions is not None
            and self.external_target is None
            and not self.generated_mask.any()
        ):
            steps = self.episode_length_buf.clamp(max=self.motions.shape[1] - 1)
            target = self.tip_motions[self.motion_ids, steps]
        else:
            target = self.fk(self.target())
        if self.cfg.feedback_tip_command_probability:
            from dexfly_interface.hoi.data.hand_command_training import (
                feedback_tip_command,
            )

            target = feedback_tip_command(
                target,
                self.fk(self.robot.data.joint_pos[:, self.fingers]),
                self.feedback_tip_mask & ~self.joint_command_required,
            )
        return target

    def set_fingertip_command(self, positions):
        positions = torch.as_tensor(positions, device=self.device, dtype=torch.float32)
        if positions.shape != (self.num_envs, 5, 3) or not torch.isfinite(positions).all():
            raise ValueError(
                "fingertip command requires finite (num_envs,5,3) palm-frame positions"
            )
        self.external_tips = positions.clone()
        self._shared_reference_cache = None

    def actual_fingertips(self):
        palm_pos = self.robot.data.body_pos_w[:, self.palm_id]
        palm_quat = self.robot.data.body_quat_w[:, self.palm_id]
        delta = self.robot.data.body_pos_w[:, self.tip_ids] - palm_pos[:, None, :]
        return quat_apply_inverse(
            palm_quat[:, None, :].expand(-1, 5, -1).reshape(-1, 4), delta.reshape(-1, 3)
        ).reshape(-1, 5, 3)

    def _pre_physics_step(self, actions):
        self.step_command_index = self.episode_length_buf.clone()
        self.step_target = self.target().clone()
        if (
            self.cfg.interface == "fingertips"
            or self.tip_tracking_reward
            or self.cfg.shared_teacher_commands
        ):
            self.step_tip_target = self.fingertip_target().clone()
        self.step_joint_required = self.joint_command_required.clone()
        self.previous_actions.copy_(self.actions)
        self.actions = actions.clamp(-1, 1).clone()

    def _apply_action(self):
        if self.cfg.action_mode == "residual":
            servo_target = (self.step_target + self.cfg.residual_scale_rad * self.actions).clamp(
                self.offset - self.scale, self.offset + self.scale
            )
        else:
            servo_target = self.actions * self.scale + self.offset
        self.robot.set_joint_position_target(servo_target, joint_ids=self.fingers)
        self.robot.set_joint_position_target(
            torch.zeros(self.num_envs, 6, device=self.device), joint_ids=self.wrist
        )

    def _shared_teacher_reference(self):
        if (
            self._shared_reference_cache is not None
            and self._shared_reference_cache[0] == self.common_step_counter
        ):
            return self._shared_reference_cache[1:]
        goal = self.target().clone()
        tips = self.fingertip_target()
        selected = ~self.joint_command_required
        if selected.any():
            from dexfly_interface.hoi.benchmark.hand_fingertip_compiler import (
                FingertipJointCompiler,
            )

            if not hasattr(self, "_tip_teacher_compiler"):
                self._tip_teacher_compiler = FingertipJointCompiler(
                    {"action_scale": self.scale.tolist(), "action_offset": self.offset.tolist()},
                    self.device,
                )
            if self.cfg.reuse_unchanged_tip_seed and not hasattr(self, "_tip_seed_cache"):
                from dexfly_interface.hoi.benchmark.hand_fingertip_compiler import (
                    FingertipSeedCache,
                )

                self._tip_seed_cache = FingertipSeedCache(self._tip_teacher_compiler)
            state = torch.cat(
                (
                    self.robot.data.joint_pos[:, self.fingers],
                    self.robot.data.joint_vel[:, self.fingers],
                    self.actions,
                ),
                dim=-1,
            )
            seed = state[:, :22]
            if hasattr(self, "teacher_geometry_prior"):
                public = torch.cat((state, tips.flatten(1)), dim=-1)
                seed = self.teacher_geometry_prior(public).clamp(-1, 1) * self.scale + self.offset
            if getattr(self.cfg, "reference_advice_probability", 0):
                seed = torch.where(self.reference_advice_mask[:, None], goal, seed)
            if self.cfg.reuse_unchanged_tip_seed:
                goal[selected] = self._tip_seed_cache(seed, tips)[selected]
            else:
                goal[selected] = self._tip_teacher_compiler(seed[selected], tips[selected])
        self._shared_reference_cache = (self.common_step_counter, goal, tips)
        return goal, tips

    def measured_self_pad_contact_features(self):
        from dexfly_interface.hoi.benchmark.hand_self_contact import (
            self_pad_contact_features,
        )

        return self_pad_contact_features(
            self.contact_sensor.data.net_forces_w, self.contact_sensor.body_names
        )

    def measured_phalanx_contact_features(self):
        from isaaclab.utils.math import matrix_from_quat

        from dexfly_interface.hoi.benchmark.hand_self_contact import (
            phalanx_contact_features,
        )

        rotation = matrix_from_quat(self.robot.data.body_quat_w[:, self.palm_id])
        return phalanx_contact_features(
            self.contact_sensor.data.net_forces_w, self.contact_sensor.body_names, rotation
        )

    def measured_command_velocity_features(self, tips):
        from dexfly_interface.hoi.benchmark.hand_command_history import (
            FingertipCommandHistory,
        )

        if not hasattr(self, "_command_history"):
            self._command_history = FingertipCommandHistory(self.step_dt)
        return self._command_history.velocity(tips, self.common_step_counter).flatten(1)

    def measured_tip_acceleration(self):
        from dexfly_interface.hoi.benchmark.hand_command_history import (
            FingertipVelocityHistory,
        )

        if not hasattr(self, "_velocity_history"):
            self._velocity_history = FingertipVelocityHistory(self.step_dt)
        _, jacobian = self.fk.with_jacobian(self.robot.data.joint_pos[:, self.fingers])
        velocity = torch.einsum(
            "bij,bj->bi", jacobian, self.robot.data.joint_vel[:, self.fingers]
        ).reshape(-1, 5, 3)
        return self._velocity_history.acceleration(velocity, self.common_step_counter).flatten(1)

    def _get_observations(self):
        policy_goal = self.target()
        if self.cfg.shared_teacher_commands:
            policy_goal, shared_tips = self._shared_teacher_reference()
        obs = torch.cat(
            (
                self.robot.data.joint_pos[:, self.fingers],
                self.robot.data.joint_vel[:, self.fingers],
                self.actions,
                self.fingertip_target().flatten(1)
                if self.cfg.interface == "fingertips"
                else policy_goal,
            ),
            dim=-1,
        )
        if self.cfg.fingertip_error_features:
            obs = torch.cat(
                (obs, (self.fingertip_target() - self.fk(obs[:, :22])).flatten(1)), dim=-1
            )
        if self.cfg.policy_context_width:
            obs = torch.cat(
                (
                    obs,
                    torch.zeros(self.num_envs, self.cfg.policy_context_width, device=self.device),
                ),
                dim=-1,
            )
        if self.cfg.derived_reference_features:
            from dexfly_interface.hoi.algorithms.reference_student import (
                reference_features,
            )
            from dexfly_interface.hoi.benchmark.hand_fingertip_compiler import (
                FingertipJointCompiler,
            )

            if not hasattr(self, "_reference_compiler"):
                self._reference_compiler = FingertipJointCompiler(
                    {"action_scale": self.scale.tolist(), "action_offset": self.offset.tolist()},
                    self.device,
                )
            features = reference_features(
                obs,
                self.cfg.derived_reference_features,
                self.fk,
                getattr(self, "reference_geometry_prior", None),
                self._reference_compiler,
                self.scale,
                self.offset,
            )
            obs = torch.cat((obs, features), dim=-1)
        if self.cfg.shared_teacher_commands:
            from dexfly_interface.hoi.benchmark.hand_teacher_commands import (
                shared_teacher_observation,
            )

            obs = shared_teacher_observation(obs, shared_tips, self.joint_command_required)
        if self.cfg.self_pad_contact_features:
            obs = torch.cat((obs, self.measured_self_pad_contact_features()), -1)
        if self.cfg.phalanx_contact_features:
            obs = torch.cat((obs, self.measured_phalanx_contact_features()), -1)
        if self.cfg.command_velocity_features:
            tips = shared_tips if self.cfg.shared_teacher_commands else self.fingertip_target()
            obs = torch.cat((obs, self.measured_command_velocity_features(tips)), -1)
        if self.cfg.measured_tip_acceleration_features:
            obs = torch.cat((obs, self.measured_tip_acceleration()), -1)
        result = {"policy": obs, "critic": obs}
        if self.cfg.critic_time_context:
            from dexfly_interface.hoi.benchmark.hand_teacher_commands import (
                critic_time_features,
            )

            clock = critic_time_features(
                self.episode_length_buf, self.effective_lengths(), self.step_dt
            )
            result["critic"] = torch.cat((obs, clock), dim=-1)
        if self.cfg.terminal_hold_success_bonus:
            result["critic"] = torch.cat(
                (result["critic"], self.terminal_hold_tracker().critic_features()), dim=-1
            )
        if self.cfg.privileged_teacher_observations:
            teacher_goal = policy_goal if self.cfg.shared_teacher_commands else self.target()
            if self.cfg.teacher_fingertip_compilation and not self.cfg.shared_teacher_commands:
                if not hasattr(self, "_tip_teacher_compiler"):
                    from dexfly_interface.hoi.benchmark.hand_fingertip_compiler import (
                        FingertipJointCompiler,
                    )

                    self._tip_teacher_compiler = FingertipJointCompiler(
                        {
                            "action_scale": self.scale.tolist(),
                            "action_offset": self.offset.tolist(),
                        },
                        self.device,
                    )
                seed = obs[:, :22]
                if hasattr(self, "teacher_geometry_prior"):
                    seed = (
                        self.teacher_geometry_prior(obs[:, :81]).clamp(-1, 1) * self.scale
                        + self.offset
                    )
                teacher_goal = self._tip_teacher_compiler(seed, self.fingertip_target())
            result["teacher"] = torch.cat(
                (
                    obs[:, :66],
                    teacher_goal,
                    torch.zeros(self.num_envs, self.cfg.teacher_context_width, device=self.device),
                ),
                dim=-1,
            )
            if self.cfg.label_shared_teacher_commands:
                from dexfly_interface.hoi.benchmark.hand_teacher_commands import (
                    shared_teacher_observation,
                )

                required = (
                    self.joint_command_required
                    if self.cfg.shared_teacher_commands
                    else self.cfg.interface == "joint_position"
                )
                result["teacher"] = shared_teacher_observation(
                    result["teacher"], self.fingertip_target(), required
                )
            if self.cfg.label_self_pad_contact_features:
                result["teacher"] = torch.cat(
                    (result["teacher"], self.measured_self_pad_contact_features()), -1
                )
        return result

    def terminal_hold_tracker(self):
        if not hasattr(self, "_terminal_hold_tracker"):
            from dexfly_interface.hoi.benchmark.hand_hold_success import (
                TerminalHoldSuccess,
            )

            self._terminal_hold_tracker = TerminalHoldSuccess(self.num_envs, self.device)
        return self._terminal_hold_tracker

    def _get_rewards(self):
        error = (
            (self.robot.data.joint_pos[:, self.fingers] - self.step_target).square().mean(dim=-1)
        )
        joint_error = error
        smoothness = (self.actions - self.previous_actions).square().mean(dim=-1)
        servo_change = ((self.actions - self.previous_actions) * self.scale).square().mean(dim=-1)
        if self.cfg.shared_teacher_commands:
            from dexfly_interface.hoi.benchmark.hand_teacher_commands import (
                shared_tracking_reward,
            )

            tip_distances = (self.actual_fingertips() - self.step_tip_target).square().sum(-1)
            tip_error = tip_distances.max(-1).values
            self.extras["log"] = {
                "joint_constraint_fraction": self.step_joint_required.float().mean(),
                "fingertip_rmse_m": tip_error.sqrt().mean(),
                "tracking_rmse_rad": joint_error.sqrt().mean(),
            }
            reward = (
                shared_tracking_reward(
                    joint_error,
                    tip_error,
                    self.step_joint_required,
                    self.cfg.joint_error_penalty,
                    self.cfg.fingertip_distance_penalty,
                )
                - 0.01 * smoothness
                - self.cfg.servo_smoothness_weight * servo_change
            )
            if self.cfg.dense_fingertip_reward_weight:
                from dexfly_interface.hoi.benchmark.hand_teacher_commands import (
                    dense_fingertip_reward,
                )

                dense = dense_fingertip_reward(
                    tip_distances,
                    self.step_joint_required,
                    self.cfg.dense_fingertip_reward_weight,
                    self.cfg.fingertip_distance_penalty,
                )
                reward = reward + dense
                self.extras["log"]["dense_fingertip_reward"] = dense.mean()
            if self.cfg.terminal_constraint_bonus:
                from dexfly_interface.hoi.benchmark.hand_teacher_commands import (
                    terminal_constraint_bonus,
                )

                bonus = terminal_constraint_bonus(
                    joint_error,
                    tip_error,
                    self.step_joint_required,
                    self.step_command_index,
                    self.effective_lengths() - 1,
                    30,
                    self.cfg.terminal_constraint_bonus,
                )
                reward = reward + bonus
                self.extras["log"]["terminal_constraint_bonus"] = bonus.mean()
            if self.cfg.tip_self_contact_force_penalty:
                from dexfly_interface.hoi.benchmark.hand_teacher_commands import (
                    tip_self_contact_penalty,
                )

                penalty = tip_self_contact_penalty(
                    self.contact_sensor.data.net_forces_w,
                    self.step_joint_required,
                    self.cfg.tip_self_contact_force_penalty,
                )
                reward = reward - penalty
                self.extras["log"]["tip_self_contact_penalty"] = penalty.mean()
            if self.cfg.terminal_hold_success_bonus:
                complete = self.terminal_hold_tracker().update(
                    self.step_command_index,
                    self.effective_lengths() - 1,
                    joint_error,
                    tip_error,
                    self.step_joint_required,
                )
                reward = reward + self.cfg.terminal_hold_success_bonus * complete.float()
                self.extras["log"]["terminal_hold_success_bonus"] = (
                    self.cfg.terminal_hold_success_bonus * complete.float()
                ).mean()
            return reward
        if self.tip_tracking_reward:
            distances = (self.actual_fingertips() - self.step_tip_target).square().sum(-1)
            if self.cfg.fingertip_reward_reduction == "mean":
                error = distances.mean(-1)
            elif self.cfg.fingertip_reward_reduction == "worst":
                error = distances.max(-1).values
            else:
                raise ValueError("fingertip reward reduction must be mean or worst")
            self.extras["log"] = {"fingertip_rmse_m": error.sqrt().mean()}
            return (
                torch.exp(-error / 0.0001)
                - self.cfg.fingertip_distance_penalty * error.sqrt()
                - 0.01 * smoothness
                - self.cfg.servo_smoothness_weight * servo_change
                - self.cfg.joint_error_penalty * joint_error
            )
        self.extras["log"] = {"tracking_rmse_rad": error.sqrt().mean()}
        return (
            torch.exp(-error / 0.01)
            - 0.01 * smoothness
            - self.cfg.joint_error_penalty * error
            - self.cfg.servo_smoothness_weight * servo_change
        )

    def _get_dones(self):
        if self.cfg.evaluation:
            empty = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            return empty, empty
        invalid = ~torch.isfinite(self.robot.data.joint_pos).all(dim=-1)
        lengths = self.effective_lengths()
        # DirectRLEnv increments this counter after executing the command.
        # The final sample is observation-only, as in resample_motion and evaluation.
        # Execute command indices 0 through L-2, then reset.
        timeout = self.episode_length_buf >= lengths - 1
        if self.cfg.terminal_hold_success_bonus:
            return invalid | timeout, torch.zeros_like(timeout)
        return invalid, timeout

    def _reset_idx(self, env_ids):
        self._shared_reference_cache = None
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        if hasattr(self, "_terminal_hold_tracker"):
            self._terminal_hold_tracker.reset(env_ids)
        if hasattr(self, "_command_history"):
            self._command_history.reset(env_ids)
        if hasattr(self, "_velocity_history"):
            self._velocity_history.reset(env_ids)
        if hasattr(self, "_tip_seed_cache"):
            self._tip_seed_cache.reset(env_ids)
        super()._reset_idx(env_ids)
        if self.cfg.shared_teacher_commands:
            self.joint_command_required[env_ids] = (
                torch.rand(len(env_ids), device=self.device)
                >= self.cfg.shared_teacher_tip_probability
            )
        if getattr(self.cfg, "reference_advice_probability", 0):
            self.reference_advice_mask[env_ids] = (
                torch.rand(len(env_ids), device=self.device) < self.cfg.reference_advice_probability
            )
        self.external_target = None
        self.external_tips = None
        if self.cfg.feedback_tip_command_probability:
            self.feedback_tip_mask[env_ids] = (
                torch.rand(len(env_ids), device=self.device)
                < self.cfg.feedback_tip_command_probability
            )
        if self.cfg.evaluation:
            self.motion_ids[env_ids] = env_ids % len(self.keys)
        else:
            self.motion_ids[env_ids] = (
                torch.randint(len(self.keys), (len(env_ids),), device=self.device)
                if self.motion_sampling_weights is None
                else torch.multinomial(self.motion_sampling_weights, len(env_ids), replacement=True)
            )
        q = self.robot.data.default_joint_pos[env_ids].clone()
        q[:, self.wrist] = 0
        initial = self.motions[self.motion_ids[env_ids], 0]
        noise = (torch.rand_like(initial) * 2 - 1) * self.cfg.reset_noise_rad
        if self.cfg.random_initial_pose_probability > 0:
            use_random = (
                torch.rand(len(env_ids), device=self.device)
                < self.cfg.random_initial_pose_probability
            )
            pool = self.initial_pose_pool
            alternate = (
                pool.sample(len(env_ids))
                if hasattr(pool, "sample")
                else pool[torch.randint(len(pool), (len(env_ids),), device=self.device)]
            )
            initial = torch.where(use_random[:, None], alternate, initial)
        q[:, self.fingers] = (initial + noise).clamp(
            self.offset - self.scale, self.offset + self.scale
        )
        self.generated_mask[env_ids] = (
            torch.rand(len(env_ids), device=self.device) < self.cfg.random_command_probability
        )
        if self.generated_mask[env_ids].any():
            self.generated_commands[env_ids] = self.command_sampler.sequence(
                q[:, self.fingers],
                self.generated_commands.shape[1],
                self.cfg.command_transition_steps,
                self.cfg.command_hold_steps,
            )
        recovery_rows = None
        if self.recovery_initial is not None:
            use_recovery = self.generated_mask[env_ids] & (
                torch.rand(len(env_ids), device=self.device)
                < self.cfg.recovery_command_probability / self.cfg.random_command_probability
            )
            count = int(use_recovery.sum())
            if count:
                rows = torch.randint(len(self.recovery_initial), (count,), device=self.device)
                selected = env_ids[use_recovery]
                recovery_rows = use_recovery.nonzero().flatten()
                q[use_recovery.nonzero().flatten()[:, None], self.fingers] = self.recovery_initial[
                    rows
                ].clamp(self.offset - self.scale, self.offset + self.scale)
                self.generated_commands[selected] = self.recovery_goals[rows, None, :].expand(
                    -1, self.generated_commands.shape[1], -1
                )
        velocity = torch.zeros_like(q)
        control = q.clone()
        if recovery_rows is not None and self.recovery_velocity is not None:
            velocity[recovery_rows[:, None], self.fingers] = self.recovery_velocity[rows]
            control[recovery_rows[:, None], self.fingers] = (
                self.offset + self.scale * self.recovery_previous_action[rows]
            )
        self.robot.write_joint_state_to_sim(q, velocity, env_ids=env_ids)
        self.robot.set_joint_position_target(control, env_ids=env_ids)
        self.actions[env_ids] = (
            0
            if self.cfg.action_mode == "residual"
            else (q[:, self.fingers] - self.offset) / self.scale
        )
        if recovery_rows is not None and self.recovery_previous_action is not None:
            self.actions[env_ids[recovery_rows]] = self.recovery_previous_action[rows]
        self.previous_actions[env_ids] = self.actions[env_ids]


def prepared_cfg(usd_path):
    cfg = HandMotionEnvCfg()
    actuator_file = GENERATED_DIR / "right_sharpa_spider_actuators.json"
    apply_actuator_settings(cfg, json.loads(actuator_file.read_text()))
    old = cfg.robot_cfg.spawn
    cfg.robot_cfg.spawn = UsdFileCfg(
        usd_path=str(Path(usd_path).resolve()),
        rigid_props=old.rigid_props,
        articulation_props=old.articulation_props,
        collision_props=old.collision_props,
        activate_contact_sensors=True,
    )
    return cfg


def apply_actuator_settings(cfg, settings):
    actuators = {}
    for name, parameters in settings.items():
        parameters = dict(parameters)
        if parameters.pop("class_type") != "isaaclab.actuators.actuator_pd:ImplicitActuator":
            raise ValueError("hand motion supports implicit position servos")
        actuators[name] = ImplicitActuatorCfg(**parameters)
    cfg.robot_cfg.actuators = actuators
