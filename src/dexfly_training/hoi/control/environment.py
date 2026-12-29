"""Incremental Isaac Lab adapter for the existing Sharpa hand-local environment."""

import json
import math
from pathlib import Path

import torch
from isaaclab.envs.mdp.actions import JointPositionAction
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg
from isaaclab.utils import configclass

from dexfly_training.hoi.benchmark.hand_fk import HandFK
from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.contact_teacher import (
    object_context,
)
from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.hand_local_env_cfg import (
    CONTACT_BODIES,
)
from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.tactile_pattern_teacher import (
    FINGERS,
    configure_tactile_pattern_teacher,
    tactile_actor_state,
)

from .geometry import (
    conjugate,
    intrinsic_xyz_quaternion,
    multiply,
    relative_pose,
    rotate,
    rotation_error,
)
from .patterns import PATTERNS, masks, sample_patterns, schedule_modes, switch_due
from .rewards import (
    aggregate_finger_contact_forces,
    goal_position_score,
    lift_contact_score,
    tracking_score,
    unwanted_link_slip,
)
from .schema import GOAL_WIDTH, GoalBatch


def _init(env):
    if hasattr(env, "v1_pattern_ids"):
        return
    cmd = env.command_manager.get_term("reference")
    n = env.num_envs
    device = env.device
    if getattr(env.cfg, "v1_real_hand_joint_limits", False):
        from dexfly_training.hoi.deploy.cluster_student import REAL_LIMITS
        from dexfly_training.hoi.robots.constants import HAND_JOINT_SUFFIXES

        if [cmd.robot.joint_names[i] for i in cmd.hand_ids] != [
            "right_" + s for s in HAND_JOINT_SUFFIXES
        ]:
            raise ValueError("Real hand limits require SDK joint order")
        env.v1_real_hand_bounds = torch.as_tensor(REAL_LIMITS, device=device)
        # Keep the source checkpoint's reference normalization and action map.
        normalization_bounds = cmd.robot.data.soft_joint_pos_limits[:, cmd.hand_ids].clone()
        cmd.robot.write_joint_limits_to_sim(
            env.v1_real_hand_bounds[None].expand(n, -1, -1).contiguous(), joint_ids=cmd.hand_ids
        )
        cmd.robot.data.soft_joint_pos_limits[:, cmd.hand_ids] = normalization_bounds
    env.v1_pattern_ids = torch.zeros(n, device=device, dtype=torch.long)
    env.v1_object_goal_valid = torch.zeros(n, device=device, dtype=torch.bool)
    env.v1_schedule_modes = torch.zeros(n, device=device, dtype=torch.long)
    env.v1_last_switch = torch.zeros(n, device=device, dtype=torch.long)
    env.v1_previous_phase = torch.full((n,), -1, device=device, dtype=torch.long)
    env.v1_phase_table = torch.full(cmd.ref_hand.shape[:2], -1, device=device, dtype=torch.long)
    records = [json.loads(Path(p).read_text()) for p in cmd.cfg.sequences]
    for i, record in enumerate(records):
        if record.get("phase_labels"):
            phases = json.loads(Path(record["phase_labels"]).read_text())
            time = torch.tensor(phases["time_s"], device=device)
            values = torch.tensor(phases["phase_id"], device=device)
            positions = torch.arange(int(cmd.valid_steps[i]), device=device) * env.step_dt
            idx = torch.searchsorted(time, positions, right=True).sub(1).clamp(0, len(time) - 1)
            env.v1_phase_table[i, : len(positions)] = values[idx]
    env.v1_fk = HandFK(device)
    env.v1_palm_id = cmd.robot.find_bodies("right_hand_C_MC")[0][0]
    env.v1_tip_ids = cmd.robot.find_bodies(
        ["right_" + f + "_fingertip" for f in FINGERS], preserve_order=True
    )[0]
    env.v1_contact_body_ids = cmd.robot.find_bodies(
        ["right_" + body for body in CONTACT_BODIES], preserve_order=True
    )[0]
    env.v1_records = records
    env.v1_reset_generation = 0
    env.v1_last_command_step = -1
    env.v1_fixed_wrist = torch.zeros((n, 6), device=device)
    env.v1_initial_object_goal = torch.zeros((n, 7), device=device)
    env.v1_had_contact = torch.zeros(n, device=device, dtype=torch.bool)
    env.v1_seeds = {}
    if getattr(env.cfg, "v1_grasp_library", None):
        for seed in json.loads(Path(env.cfg.v1_grasp_library).read_text())["states"]:
            if not seed.get("validated_object_contact", False):
                raise ValueError("Grasp initialization must come from measured object contact")
            env.v1_seeds.setdefault(seed["reference_key"], []).append(seed)
    if getattr(env.cfg, "v1_log_dir", None):
        Path(env.cfg.v1_log_dir).mkdir(parents=True, exist_ok=True)


def _object_state(env):
    cmd = env.command_manager.get_term("reference")
    robot = cmd.robot
    palm = env.v1_palm_id
    obj = env.scene["object"].data
    wxyz = robot.data.body_quat_w[:, palm]
    wq = wxyz[:, [1, 2, 3, 0]]
    oq = obj.root_quat_w[:, [1, 2, 3, 0]]
    wp = robot.data.body_pos_w[:, palm]
    op = obj.root_pos_w
    pose = relative_pose(wp, wq, op, oq)
    wv = robot.data.body_lin_vel_w[:, palm]
    wa = robot.data.body_ang_vel_w[:, palm]
    linear = rotate(conjugate(wq), obj.root_lin_vel_w - wv - torch.linalg.cross(wa, op - wp))
    angular = rotate(conjugate(wq), obj.root_ang_vel_w - wa)
    return pose, torch.cat((linear, angular), -1)


def reset_v1(env, env_ids):
    _init(env)
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    cmd = env.command_manager.get_term("reference")
    cfg = env.cfg
    selected_seeds = {}
    if env.v1_seeds:
        for i in ids.tolist():
            record = env.v1_records[int(cmd.env_episode[i])]
            options = env.v1_seeds.get(record["key"], [])
            if not cmd.object_present[i]:
                continue
            if not options:
                raise ValueError(f"No validated grasp for {record['key']}")
            seed = options[int(torch.randint(len(options), (1,)))]
            selected_seeds[i] = seed
            cmd.time_step[i] = min(
                seed["reference_frame"], int(cmd.valid_steps[cmd.env_episode[i]]) - 1
            )
            index = torch.tensor([i], device=env.device)
            cmd._reset_to_reference(index)
            q = cmd.robot.data.joint_pos[index].clone()
            q[:, cmd.hand_ids] = torch.tensor(seed["q"], device=env.device)
            q[:, cmd.wrist_ids] = torch.tensor(seed["wrist_q"], device=env.device)
            cmd.robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=index)
            state = env.scene["object"].data.default_root_state[index].clone()
            state[:, :7] = torch.tensor(seed["object_xyz_wxyz"], device=env.device)
            state[:, :3] += env.scene.env_origins[index]
            state[:, 7:] = 0.0
            env.scene["object"].write_root_state_to_sim(state, env_ids=index)
    env.v1_had_contact[ids] = False
    available = cmd.object_present[ids]
    env.v1_pattern_ids[ids] = sample_patterns(available, cfg.v1_pattern_weights)
    env.v1_object_goal_valid[ids] = available & (
        torch.rand(len(ids), device=env.device) < cfg.v1_object_goal_probability
    )
    env.v1_object_goal_valid[ids] |= env.v1_pattern_ids[ids] >= 5
    env.v1_schedule_modes[ids] = schedule_modes(len(ids), cfg.v1_schedule_ratios, env.device)
    env.v1_last_switch[ids] = env.common_step_counter
    env.v1_previous_phase[ids] = env.v1_phase_table[cmd.env_episode[ids], cmd.time_step[ids]]
    env.v1_fixed_wrist[ids] = cmd.wrist_reference[ids]
    # Use reference geometry at reset, not a noisy sensor measurement.
    reference_wrist = cmd.wrist_reference[ids]
    palm = reference_wrist[:, :3] + torch.tensor([0.0, 0.0, 0.2], device=env.device)
    env.v1_initial_object_goal[ids] = relative_pose(
        palm,
        intrinsic_xyz_quaternion(reference_wrist[:, 3:]),
        cmd.object_reference_pos[ids],
        cmd.object_reference_quat[ids][:, [1, 2, 3, 0]],
    )
    for i, seed in selected_seeds.items():
        wrist = torch.tensor(seed["wrist_q"], device=env.device)
        obj = torch.tensor(seed["object_xyz_wxyz"], device=env.device)
        env.v1_fixed_wrist[i] = wrist
        env.v1_initial_object_goal[i] = relative_pose(
            wrist[:3] + torch.tensor([0.0, 0.0, 0.2], device=env.device),
            intrinsic_xyz_quaternion(wrist[3:]),
            obj[:3],
            obj[[4, 5, 6, 3]],
        )
    env.v1_reset_generation += 1
    _log_patterns(env, ids, "reset")


def _log_patterns(env, ids, reason):
    if not getattr(env.cfg, "v1_log_dir", None):
        return
    cmd = env.command_manager.get_term("reference")
    joint, tip = masks(
        env.v1_pattern_ids[ids], cmd.object_present[ids], env.cfg.v1_full_reference_observation
    )
    # Transfer each batch once instead of synchronizing CUDA for every log field per reset.
    times = (cmd.time_step[ids] * env.step_dt).tolist()
    episodes = cmd.env_episode[ids].tolist()
    patterns = env.v1_pattern_ids[ids].tolist()
    valid = env.v1_object_goal_valid[ids].tolist()
    joint_rows, tip_rows = joint.tolist(), tip.tolist()
    with (Path(env.cfg.v1_log_dir) / "pattern_events.jsonl").open("a") as stream:
        for row, i in enumerate(ids.tolist()):
            stream.write(
                json.dumps(
                    {
                        "step": env.common_step_counter,
                        "time_s": times[row],
                        "env_id": i,
                        "reference_key": env.v1_records[episodes[row]]["key"],
                        "pattern": PATTERNS[patterns[row]],
                        "joint_mask": joint_rows[row],
                        "tip_mask": tip_rows[row],
                        "object_valid": bool(valid[row]),
                        "reason": reason,
                    }
                )
                + "\n"
            )


def update_patterns(env):
    _init(env)
    if env.v1_last_command_step == env.common_step_counter:
        return
    env.v1_last_command_step = env.common_step_counter
    cmd = env.command_manager.get_term("reference")
    phase = env.v1_phase_table[cmd.env_episode, cmd.time_step]
    due = switch_due(
        env.v1_schedule_modes,
        phase != env.v1_previous_phase,
        phase >= 0,
        env.common_step_counter - env.v1_last_switch,
        env.cfg.v1_random_switch_probability,
        env.cfg.v1_min_switch_steps,
        torch.rand(env.num_envs, device=env.device),
    )
    ids = due.nonzero().flatten()
    env.v1_previous_phase = phase
    if len(ids):
        env.v1_pattern_ids[ids] = sample_patterns(
            cmd.object_present[ids], env.cfg.v1_pattern_weights
        )
        env.v1_object_goal_valid[ids] |= env.v1_pattern_ids[ids] >= 5
        env.v1_last_switch[ids] = env.common_step_counter
        _log_patterns(env, ids, "switch")


def goals(env):
    update_patterns(env)
    key = (env.common_step_counter, env.v1_reset_generation)
    if getattr(env, "_v1_goal_key", None) == key:
        return env._v1_goal
    cmd = env.command_manager.get_term("reference")
    cfg = env.cfg
    n = env.num_envs
    editor = getattr(env, "button_training_editor", None)
    if editor is not None:
        q_batch, wrist_batch, pos_batch, quat_batch, idx_batch = editor.sample(
            torch.tensor([cfg.v1_lookahead_steps], device=env.device)
        )
        q = q_batch[:, 0]
        wrist = wrist_batch[:, 0]
        object_pos = pos_batch[:, 0]
        object_quat = quat_batch[:, 0]
        idx = idx_batch[:, 0]
    else:
        idx = (cmd.time_step + cfg.v1_lookahead_steps).minimum(cmd.valid_steps[cmd.env_episode] - 1)
        if cfg.v1_object_goal_type == "terminal_pose":
            obj_idx = cmd.valid_steps[cmd.env_episode] - 1
        else:
            obj_idx = idx
        q = cmd.ref_hand[cmd.env_episode, idx]
        wrist = cmd.spatial_wrist(cmd.ref_wrist[cmd.env_episode, obj_idx])
        object_pos = cmd.spatial_position(cmd.ref_object_pos[cmd.env_episode, obj_idx])
        object_quat = cmd.spatial_orientation(cmd.ref_object_quat[cmd.env_episode, obj_idx])
    tip = env.v1_fk(q)
    palm = wrist[:, :3] + torch.tensor([0.0, 0.0, 0.2], device=env.device)
    target = relative_pose(
        palm, intrinsic_xyz_quaternion(wrist[:, 3:]), object_pos, object_quat[:, [1, 2, 3, 0]]
    )
    if cfg.v1_task_mode != "trajectory":
        target = env.v1_initial_object_goal.clone()
        if cfg.v1_task_mode == "rotation":
            angles = torch.zeros((n, 3), device=env.device)
            angles[:, 2] = cfg.v1_rotation_rad
            target[:, 3:] = multiply(intrinsic_xyz_quaternion(angles), target[:, 3:])
        elif cfg.v1_task_mode == "translation":
            target[:, :3] += torch.tensor(cfg.v1_translation_m, device=env.device)
    current, velocity = _object_state(env)
    joint_mask, tip_mask = masks(
        env.v1_pattern_ids, cmd.object_present, cfg.v1_full_reference_observation
    )
    if hasattr(env, "v1_custom_masks"):
        joint_mask, tip_mask = env.v1_custom_masks
    valid = env.v1_object_goal_valid.clone()
    phase = env.v1_phase_table[cmd.env_episode, idx]
    phase_valid = phase >= 0
    phase_onehot = torch.nn.functional.one_hot(phase.clamp(0, 3), 4)
    bounds = cmd.robot.data.soft_joint_pos_limits[0, cmd.hand_ids]
    mid = bounds.mean(-1)
    half = (bounds[:, 1] - bounds[:, 0]) / 2
    normalized_q = (q - mid) / half.clamp_min(1e-6)
    encoded_target = target.clone()
    encoded_target[:, :3] /= 0.2
    encoded_current = current.clone()
    encoded_current[:, :3] /= 0.2
    goal_type = torch.zeros((n, 2), device=env.device)
    goal_type[
        :, int(cfg.v1_object_goal_type == "terminal_pose" or cfg.v1_task_mode != "trajectory")
    ] = 1
    batch = GoalBatch(
        normalized_q,
        joint_mask,
        tip / 0.1,
        tip_mask,
        encoded_target,
        valid[:, None],
        encoded_current,
        valid[:, None],
        velocity,
        ((idx - cmd.time_step) * env.step_dt)[:, None],
        goal_type,
        phase_onehot,
        phase_valid[:, None],
        torch.nn.functional.one_hot(env.v1_pattern_ids, 7),
    )
    result = {
        "packed": batch.pack(),
        "q": q,
        "tips": tip,
        "joint_mask": joint_mask,
        "tip_mask": tip_mask,
        "object_target": target,
        "object_valid": valid,
        "target_timestamp_s": idx * env.step_dt,
        "pattern_ids": env.v1_pattern_ids.clone(),
    }
    env._v1_goal_key = key
    env._v1_goal = result
    return result


class V1FingerAction(JointPositionAction):
    def reset(self, env_ids=None):
        super().reset(env_ids)
        if not hasattr(self, "_previous_targets"):
            self._previous_targets = self._asset.data.joint_pos[:, self._joint_ids].clone()
        ids = slice(None) if env_ids is None else env_ids
        self._previous_targets[ids] = self._asset.data.joint_pos[ids][:, self._joint_ids]
        if not hasattr(self, "_reset_pending"):
            self._reset_pending = torch.zeros(
                self._previous_targets.shape[0],
                device=self._previous_targets.device,
                dtype=torch.bool,
            )
        self._reset_pending[ids] = True
        delay_max = getattr(self._env.cfg, "v1_action_delay_max_steps", 0)
        if delay_max:
            if not hasattr(self, "_delay_targets"):
                self._delay_targets = (
                    self._asset.data.joint_pos[:, self._joint_ids][:, None, :]
                    .expand(-1, delay_max + 1, -1)
                    .clone()
                )
                self._delay_steps = torch.zeros(
                    self._delay_targets.shape[0],
                    device=self._delay_targets.device,
                    dtype=torch.long,
                )
            current = self._asset.data.joint_pos[ids][:, self._joint_ids]
            self._delay_targets[ids] = current[:, None, :]
            self._delay_steps[ids] = torch.randint(
                0, delay_max + 1, (len(current),), device=current.device
            )

    def process_actions(self, actions):
        self._env._v1_action_goal = goals(self._env)
        pose, _ = _object_state(self._env)
        target = self._env._v1_action_goal["object_target"]
        self._env._v1_start_error = (pose[:, :3] - target[:, :3]).norm(
            dim=-1
        ) + 0.05 * rotation_error(pose[:, 3:], target[:, 3:])
        super().process_actions(actions)
        residual_scale = self._env.cfg.v1_joint_reference_residual_scale
        if residual_scale is not None:
            from .actions import visible_joint_residual

            g = self._env._v1_action_goal
            self._processed_actions[:] = visible_joint_residual(
                self._processed_actions,
                self._raw_actions,
                self._scale,
                g["q"],
                g["joint_mask"],
                residual_scale,
            )
        alpha = self._env.cfg.v1_action_smoothing_alpha
        if alpha < 1:
            if not hasattr(self, "_previous_targets"):
                self._previous_targets = self._asset.data.joint_pos[:, self._joint_ids].clone()
            if hasattr(self, "_reset_pending"):
                self._previous_targets.copy_(
                    torch.where(
                        self._reset_pending[:, None],
                        self._asset.data.joint_pos[:, self._joint_ids],
                        self._previous_targets,
                    )
                )
                self._reset_pending.zero_()
            self._processed_actions.mul_(alpha).add_(self._previous_targets, alpha=1 - alpha)
            self._previous_targets.copy_(self._processed_actions)
        if getattr(self._env.cfg, "v1_action_delay_max_steps", 0):
            self._delay_targets = torch.roll(self._delay_targets, 1, dims=1)
            self._delay_targets[:, 0] = self._processed_actions
            self._processed_actions.copy_(
                self._delay_targets[
                    torch.arange(self._delay_steps.numel(), device=self._delay_steps.device),
                    self._delay_steps,
                ]
            )
        if getattr(self._env.cfg, "v1_real_hand_joint_limits", False):
            bounds = self._env.v1_real_hand_bounds
            self._processed_actions.clamp_(bounds[:, 0], bounds[:, 1])
            if hasattr(self, "_previous_targets"):
                self._previous_targets.copy_(self._processed_actions)

    def apply_actions(self):
        super().apply_actions()
        if self._env.cfg.v1_task_mode != "trajectory":
            cmd = self._env.command_manager.get_term("reference")
            self._asset.set_joint_position_target(self._env.v1_fixed_wrist, joint_ids=cmd.wrist_ids)


def v1_actor_command(env):
    return goals(env)["packed"]


def v1_critic(env):
    g = goals(env)
    cmd = env.command_manager.get_term("reference")
    robot = cmd.robot
    return torch.cat(
        (
            robot.data.joint_pos[:, cmd.hand_ids],
            robot.data.joint_vel[:, cmd.hand_ids],
            env.action_manager.action[:, :22],
            object_context(env),
            g["q"],
            g["tips"].flatten(1),
            g["packed"],
        ),
        -1,
    )


def _reward_goal(env):
    return env._v1_action_goal if hasattr(env, "_v1_action_goal") else goals(env)


def hand_reward(env):
    g = _reward_goal(env)
    cmd = env.command_manager.get_term("reference")
    q = cmd.robot.data.joint_pos[:, cmd.hand_ids]
    if env.cfg.v1_tracking_style == "dexx":
        from .rewards import dexx_hand_tracking

        return dexx_hand_tracking(q, g["q"], env.v1_fk(q), g["tips"], wide_scale=env.cfg.v1_tip_std)
    return tracking_score(
        q,
        g["q"],
        env.v1_fk(q),
        g["tips"],
        g["joint_mask"],
        g["tip_mask"],
        tip_std=env.cfg.v1_tip_std,
    )


def free_hand_reward(env):
    cmd = env.command_manager.get_term("reference")
    return hand_reward(env) * (~cmd.object_present).to(torch.float32)


def _contact(env):
    return torch.stack(
        [env.scene["actor_tactile_" + f].data.force_matrix_w[:, 0].sum(1) for f in FINGERS], 1
    )


def _object_contact_by_finger(env):
    """Object-filtered PhysX load across every collision-bearing hand link."""
    return aggregate_finger_contact_forces(_object_contact_by_link(env), CONTACT_BODIES)


def _object_contact_by_link(env):
    return torch.stack(
        [
            env.scene["grasp_" + body].data.force_matrix_w[:, 0, 0, :].norm(dim=-1)
            for body in CONTACT_BODIES
        ],
        dim=-1,
    )


def object_position_reward(env):
    g = _reward_goal(env)
    pose, _ = _object_state(env)
    if env.cfg.v1_tracking_style == "dexx":
        return (
            torch.exp(
                -env.cfg.v1_object_position_decay
                * (pose[:, :3] - g["object_target"][:, :3]).norm(dim=-1)
            )
            * g["object_valid"]
        )
    return goal_position_score(
        pose[:, :3], g["object_target"][:, :3], g["object_valid"], env.cfg.v1_object_position_std
    )


def object_angle(env, goal):
    pose, _ = _object_state(env)
    error = rotation_error(pose[:, 3:], goal["object_target"][:, 3:])
    for identity, spec in env.cfg.v1_symmetries.items():
        ids = torch.tensor(
            [
                record.get("object_model_id", Path(record.get("object_usd", "")).stem) == identity
                for record in env.v1_records
            ],
            device=env.device,
        )[env.command_manager.get_term("reference").env_episode]
        if not ids.any():
            continue
        if spec == "cube24":
            from scipy.spatial.transform import Rotation

            sym = torch.tensor(
                Rotation.create_group("O").as_quat(), device=env.device, dtype=pose.dtype
            )
            error[ids] = rotation_error(
                pose[ids, 3:], goal["object_target"][ids, 3:], symmetries=sym
            )
        elif spec == "continuous_z":
            error[ids] = rotation_error(
                pose[ids, 3:], goal["object_target"][ids, 3:], continuous_axis=[0.0, 0.0, 1.0]
            )
        else:
            raise ValueError("Symmetry must be cube24 or continuous_z")
    return error


def object_orientation_reward(env):
    g = _reward_goal(env)
    if env.cfg.v1_tracking_style == "dexx":
        return (
            torch.exp(-env.cfg.v1_object_rotation_decay * object_angle(env, g)) * g["object_valid"]
        )
    return (
        torch.exp(-object_angle(env, g).square() / env.cfg.v1_object_rotation_std**2)
        * g["object_valid"]
    )


def object_pose_fine_reward(env, position_radius=0.03, rotation_radius=0.5235987755982988):
    from .rewards import fine_pose_score

    g = _reward_goal(env)
    pose, _ = _object_state(env)
    distance = (pose[:, :3] - g["object_target"][:, :3]).norm(dim=-1)
    return fine_pose_score(
        distance, object_angle(env, g), g["object_valid"], position_radius, rotation_radius
    )


def progress_reward(env):
    g = _reward_goal(env)
    pose, _ = _object_state(env)
    error = (pose[:, :3] - g["object_target"][:, :3]).norm(dim=-1) + 0.05 * object_angle(env, g)
    return (getattr(env, "_v1_start_error", error) - error).clamp(-0.1, 0.1) * g["object_valid"]


def contact_reward(env):
    from .rewards import penalty_force

    return penalty_force(_object_contact_by_finger(env), _reward_goal(env)["object_valid"])


def retention_reward(env):
    g = _reward_goal(env)
    contact = _object_contact_by_finger(env) > 0.5
    held = contact.sum(-1) >= 2
    env.v1_had_contact |= held
    return held.float() * g["object_valid"]


def goal_lift_hold_reward(env):
    g = _reward_goal(env)
    cmd = env.command_manager.get_term("reference")
    initial = cmd.spatial_position(cmd.ref_object_pos[cmd.env_episode, 0])[:, 2]
    desired_lift = cmd.target_lift[cmd.env_episode]
    actual_lift = env.scene["object"].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2] - initial
    contacts = (_object_contact_by_finger(env) > 0.5).sum(-1)
    return lift_contact_score(actual_lift, desired_lift, contacts, g["object_valid"])


def tracking_contact_goal_reward(env, force_threshold_N=0.5):
    """Reward object-filtered fingertip-pad contacts inside the commanded patches.

    Contact points/normals come from PhysX; FK proximity is never counted as
    contact. The actor receives only the static command, not these measurements.
    """
    if not hasattr(env, "_tracking_contact_goal_points"):
        return torch.zeros(env.num_envs, device=env.device)
    from dexfly_training.hoi.benchmark.physics import read_object_contact_regions

    from .tracking_contact import contact_goal_region_score

    obj = env.scene["object"].data
    point_rows = []
    normal_rows = []
    valid_rows = []
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        point, normal, valid, _ = read_object_contact_regions(
            env.scene[f"grasp_{finger}_elastomer"],
            env.physics_dt,
            obj.root_pos_w,
            obj.root_quat_w,
            force_threshold_N,
        )
        point_rows.append(point)
        normal_rows.append(normal)
        valid_rows.append(valid)
    points = torch.stack(point_rows, dim=1)
    normals = torch.stack(normal_rows, dim=1)
    measured = torch.stack(valid_rows, dim=1)
    required = env._tracking_contact_goal_mask
    goal_points = env._tracking_contact_goal_points
    goal_normals = env._tracking_contact_goal_normals
    radius = env._tracking_contact_goal_radius
    distance = (points - goal_points).norm(dim=-1)
    # Require a compatible surface orientation as well as a point in the patch.
    normal_ok = (normals * goal_normals).sum(-1) >= 0.5
    valid = measured & normal_ok
    minimum = torch.where(valid, distance, torch.full_like(distance, float("inf")))
    score = contact_goal_region_score(minimum, valid, required, radius)
    present = env.command_manager.get_term("reference").object_present
    return score * present.to(score.dtype)


def terminal_goal_position_reward(env):
    cmd = env.command_manager.get_term("reference")
    obj = env.scene["object"].data
    end = cmd.valid_steps[cmd.env_episode] - 1
    target = cmd.spatial_position(cmd.ref_object_pos[cmd.env_episode, end]) + env.scene.env_origins
    return torch.exp(-15 * (obj.root_pos_w - target).norm(dim=-1)) * cmd.object_present.float()


def terminal_goal_orientation_reward(env):
    cmd = env.command_manager.get_term("reference")
    obj = env.scene["object"].data
    end = cmd.valid_steps[cmd.env_episode] - 1
    target = cmd.spatial_orientation(cmd.ref_object_quat[cmd.env_episode, end])
    angle = rotation_error(obj.root_quat_w[:, [1, 2, 3, 0]], target[:, [1, 2, 3, 0]])
    return torch.exp(-3 * angle) * cmd.object_present.float()


def slip_penalty(env):
    g = _reward_goal(env)
    cmd = env.command_manager.get_term("reference")
    robot = cmd.robot
    obj = env.scene["object"].data
    enabled = g["object_valid"] & (
        (env.cfg.v1_task_mode == "hold")
        | getattr(env.cfg, "v1_trajectory_slip", False)
        | (getattr(env.cfg, "v1_reward_mode", "standard") == "mixed_goal")
    )
    return unwanted_link_slip(
        robot.data.body_lin_vel_w[:, env.v1_contact_body_ids],
        obj.root_lin_vel_w,
        obj.root_ang_vel_w,
        robot.data.body_pos_w[:, env.v1_contact_body_ids],
        obj.root_pos_w,
        _object_contact_by_link(env),
        CONTACT_BODIES,
        enabled,
    )


def drop_penalty(env):
    g = _reward_goal(env)
    pose, _ = _object_state(env)
    contact = _object_contact_by_finger(env) > 0.5
    # Retention may have zero weight, so drop detection owns its contact history.
    env.v1_had_contact |= (contact.sum(-1) >= 2) & g["object_valid"]
    lost = ~contact.any(-1)
    return (
        env.v1_had_contact & lost & ((pose[:, :3] - g["object_target"][:, :3]).norm(dim=-1) > 0.1)
    ).float() * g["object_valid"]


def penetration_penalty(env):
    # PhysX signed separations, measured only at object-filtered soft-pad contacts.
    penalty = torch.zeros(env.num_envs, device=env.device)
    for finger in FINGERS:
        sensor = env.scene["actor_tactile_" + finger]
        _, _, _, separations, counts, starts = sensor.contact_physx_view.get_contact_data(
            dt=env.physics_dt
        )
        counts = counts.flatten().long()
        starts = starts.flatten().long()
        rows = torch.repeat_interleave(torch.arange(len(counts), device=env.device), counts)
        offsets = torch.arange(len(rows), device=env.device) - torch.repeat_interleave(
            counts.cumsum(0) - counts, counts
        )
        depths = (-separations[starts[rows] + offsets].reshape(-1) - 0.002).clamp_min(0)
        per_pair = torch.zeros(len(counts), device=env.device)
        per_pair.scatter_reduce_(0, rows, depths, reduce="amax", include_self=True)
        penalty += per_pair.reshape(env.num_envs, -1).amax(-1) / 0.01
    return penalty / 5 * _reward_goal(env)["object_valid"]


def joint_limit_penalty(env):
    cmd = env.command_manager.get_term("reference")
    q = cmd.robot.data.joint_pos[:, cmd.hand_ids]
    bounds = cmd.robot.data.soft_joint_pos_limits[:, cmd.hand_ids]
    return (
        ((bounds[:, :, 0] - q).clamp_min(0) + (q - bounds[:, :, 1]).clamp_min(0)).square().mean(-1)
    )


def final_object_reward(env):
    cmd = env.command_manager.get_term("reference")
    obj = env.scene["object"].data
    end = cmd.valid_steps[cmd.env_episode] - 1
    pos = cmd.spatial_position(cmd.ref_object_pos[cmd.env_episode, end]) + env.scene.env_origins
    quat = cmd.spatial_orientation(cmd.ref_object_quat[cmd.env_episode, end])
    distance = (obj.root_pos_w - pos).norm(dim=-1)
    angle = rotation_error(obj.root_quat_w[:, [1, 2, 3, 0]], quat[:, [1, 2, 3, 0]])
    window = env.cfg.v1_final_reward_window
    offsets = torch.arange(window, device=env.device)
    indices = (end[:, None] - offsets).clamp_min(0)
    from .spatial_augmentation import transform_position

    trailing = (
        transform_position(
            cmd.ref_object_pos[cmd.env_episode[:, None], indices],
            cmd.spatial_pivot[:, None],
            cmd.spatial_translation[:, None],
            cmd.spatial_yaw[:, None],
        )
        + env.scene.env_origins[:, None]
    )
    approach = (obj.root_pos_w[:, None] - trailing).norm(dim=-1).amin(-1)
    ramp = ((cmd.time_step.float() - (end - window + 1)) / window).clamp(0, 1)
    return (
        (30 * torch.exp(-15 * distance) + 5 * torch.exp(-3 * angle) + torch.exp(-15 * approach))
        * ramp
        * cmd.object_present
    )


@configclass
class V1ActorObservations(ObservationGroupCfg):
    state_history = ObservationTermCfg(
        func=tactile_actor_state, history_length=8, flatten_history_dim=True
    )
    goal = ObservationTermCfg(func=v1_actor_command)

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False


@configclass
class V1CriticObservations(ObservationGroupCfg):
    command = ObservationTermCfg(func=v1_critic)

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False


@configclass
class V1Observations:
    policy = V1ActorObservations()
    critic = V1CriticObservations()


def action_group_rate_l2(env, start, stop):
    actions = env.action_manager
    delta = actions.action[:, start:stop] - actions.prev_action[:, start:stop]
    return delta.square().sum(dim=1)


def exclude_hand_from_plate(env, env_ids, record):
    """Filter only each support plate's pairs with the same environment's hand bodies."""
    from pxr import Sdf, Usd, UsdPhysics

    stage = env.scene.stage
    first = env.scene.env_prim_paths[0] + "/Robot"
    links = [
        prim.GetPath().MakeRelativePath(Sdf.Path(first))
        for prim in Usd.PrimRange(stage.GetPrimAtPath(first))
        if prim.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    if not links:
        raise RuntimeError("No robot rigid bodies found for plate filtering")
    with Sdf.ChangeBlock():
        for path in env.scene.env_prim_paths:
            plate = stage.GetPrimAtPath(path + "/Plate")
            if not plate.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError(f"Missing support plate at {path}")
            robot = Sdf.Path(path + "/Robot")
            targets = [robot.AppendPath(link) for link in links]
            relation = UsdPhysics.FilteredPairsAPI.Apply(plate).CreateFilteredPairsRel()
            relation.SetTargets(list(dict.fromkeys([*relation.GetTargets(), *targets])))
    for path in (env.scene.env_prim_paths[0], env.scene.env_prim_paths[-1]):
        plate = stage.GetPrimAtPath(path + "/Plate")
        targets = plate.GetRelationship("physics:filteredPairs").GetTargets()
        assert all(
            stage.GetPrimAtPath(target).HasAPI(UsdPhysics.RigidBodyAPI) for target in targets
        )
        assert all(target.HasPrefix(Sdf.Path(path + "/Robot")) for target in targets)
        for body in (plate, stage.GetPrimAtPath(path + "/Object")):
            assert any(
                p.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
                for p in Usd.PrimRange(body, Usd.TraverseInstanceProxies())
            )
    Path(record).write_text(
        json.dumps(
            dict(
                environments=len(env.scene.env_prim_paths),
                robot_bodies_per_plate=len(links),
                relative_bodies=list(map(str, links)),
            ),
            indent=2,
        )
    )


def configure_v1(cfg, settings, log_dir=None):
    if settings.get("disable_hand_plate_collision"):
        cfg.events.hand_plate_filter = EventTermCfg(
            func=exclude_hand_from_plate,
            mode="prestartup",
            params={"record": str(Path(log_dir).parent / "hand_plate_filter.json")},
        )
    cfg.commands.reference.table_grasp_start_at_zero = settings.get(
        "table_grasp_start_at_zero", False
    )
    if not settings.get("support_surface", True):
        cfg.scene.plate = None
        if hasattr(cfg.events, "reference_plate"):
            cfg.events.reference_plate = None
    stage = int(settings["stage"])
    if stage not in [1, 2, 3]:
        raise ValueError("Stage must be 1, 2, or 3")
    if hasattr(cfg.actions, "wrist_residual"):
        raise ValueError("Configure V1 before adding residual actions")
    configure_tactile_pattern_teacher(cfg, PATTERNS[:5], settings.get("history_length", 8))
    cfg.events.reference_patterns = None
    cfg.actions.hand.class_type = V1FingerAction
    cfg.v1_real_hand_joint_limits = bool(settings.get("real_hand_joint_limits", False))
    cfg.commands.reference.real_hand_joint_limits = cfg.v1_real_hand_joint_limits
    cfg.v1_action_smoothing_alpha = settings.get("action_smoothing_alpha", 1.0)
    if not 0 < cfg.v1_action_smoothing_alpha <= 1:
        raise ValueError("Action smoothing alpha must be in (0,1]")
    cfg.v1_tracking_style = settings.get("tracking_reward_style", "default")
    cfg.v1_action_delay_max_steps = int(settings.get("action_delay_max_steps", 0))
    if cfg.v1_action_delay_max_steps < 0 or cfg.v1_action_delay_max_steps > 3:
        raise ValueError("Action delay must be 0-3 control steps")
    cfg.v1_object_position_decay = float(settings.get("object_position_decay", 80.0))
    cfg.v1_object_rotation_decay = float(settings.get("object_rotation_decay", 4.0))
    if not all(
        0 < v < float("inf") for v in (cfg.v1_object_position_decay, cfg.v1_object_rotation_decay)
    ):
        raise ValueError("Object reward decay must be finite and positive")
    cfg.v1_full_reference_observation = settings.get("full_reference_observation", False)
    spatial = settings.get("spatial_augmentation", {})
    translation = tuple(spatial.get("translation_m", [0.0, 0.0, 0.0]))
    yaw = float(spatial.get("yaw_rad", 0.0))
    if (
        len(translation) != 3
        or any(not math.isfinite(x) or x < 0 for x in translation)
        or not math.isfinite(yaw)
        or yaw < 0
    ):
        raise ValueError("Spatial augmentation requires finite nonnegative xyz ranges and yaw")
    if translation[2] != 0:
        raise ValueError(
            "Vertical augmentation requires moving the support surface; use planar translation"
        )
    if settings.get("grasp_library") and (any(translation) or yaw):
        raise ValueError(
            "Measured grasp-library initialization has not been adapted to spatial augmentation"
        )
    cfg.commands.reference.spatial_translation_m = translation
    cfg.commands.reference.spatial_yaw_rad = yaw
    wrist_offset = settings.get("wrist_offset", {})
    for field in ("translation_m", "rotation_rad"):
        values = tuple(wrist_offset.get(field, [0.0, 0.0, 0.0]))
        if len(values) != 3 or any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("Wrist offset ranges must be finite nonnegative xyz triples")
        setattr(cfg.commands.reference, "wrist_offset_" + field, values)
    probability = float(wrist_offset.get("probability", 0.0))
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Wrist offset probability must be in [0,1]")
    cfg.commands.reference.wrist_offset_probability = probability
    for field, default in (
        ("episode_ramp_steps", 30),
        ("curriculum_start_steps", 0),
        ("curriculum_ramp_steps", 0),
        ("curriculum_offset_steps", 0),
    ):
        value = wrist_offset.get(field, default)
        if (
            not isinstance(value, int)
            or value < 0
            or (field == "episode_ramp_steps" and value == 0)
        ):
            raise ValueError(
                "Wrist offset curriculum requires nonnegative steps and a positive episode ramp"
            )
        setattr(cfg.commands.reference, "wrist_offset_" + field, value)
    reset_position_noise = float(settings.get("object_reset_position_noise_m", 0.0))
    reset_yaw_noise = float(settings.get("object_reset_yaw_noise_rad", 0.0))
    reset_noise_probability = float(settings.get("object_reset_noise_probability", 1.0))
    if not (
        math.isfinite(reset_position_noise)
        and reset_position_noise >= 0
        and math.isfinite(reset_yaw_noise)
        and reset_yaw_noise >= 0
        and math.isfinite(reset_noise_probability)
        and 0 <= reset_noise_probability <= 1
    ):
        raise ValueError(
            "Object reset perturbation must be finite, nonnegative, and probability in [0,1]"
        )
    cfg.commands.reference.object_pos_noise = reset_position_noise
    cfg.commands.reference.object_yaw_noise = reset_yaw_noise
    cfg.commands.reference.object_pos_noise_probability = reset_noise_probability
    object_noise_curriculum = settings.get("object_reset_noise_curriculum", {})
    for field in ("start_steps", "ramp_steps", "offset_steps"):
        value = object_noise_curriculum.get(field, 0)
        if not isinstance(value, int) or value < 0:
            raise ValueError("Object reset noise curriculum steps must be nonnegative integers")
        setattr(cfg.commands.reference, "object_noise_curriculum_" + field, value)
    for field in ("start_steps", "ramp_steps", "offset_steps"):
        value = spatial.get("curriculum_" + field, 0)
        if not isinstance(value, int) or value < 0:
            raise ValueError("Spatial curriculum steps must be nonnegative integers")
        setattr(cfg.commands.reference, "spatial_curriculum_" + field, value)
    cfg.commands.reference.random_start = settings.get("reference_random_start", False)
    cfg.commands.reference.random_start_max_frac = settings.get(
        "reference_start_max_fraction", 0.98
    )
    open_probability = float(settings.get("open_hand_reset_probability", 0.0))
    open_pause = settings.get("open_hand_reset_pause_steps", 0)
    if (
        not math.isfinite(open_probability)
        or not 0 <= open_probability <= 1
        or not isinstance(open_pause, int)
        or open_pause < 0
    ):
        raise ValueError(
            "Open-hand reset requires probability in [0,1] and nonnegative pause steps"
        )
    cfg.commands.reference.open_hand_reset_probability = open_probability
    cfg.commands.reference.open_hand_reset_pause_steps = open_pause
    cfg.commands.reference.initialization_curriculum_steps = settings.get(
        "initialization_curriculum_steps", 0
    )
    cfg.commands.reference.initialization_curriculum_offset_steps = settings.get(
        "initialization_curriculum_offset_steps", 0
    )
    cfg.commands.reference.initialization_start_fraction = settings.get(
        "initialization_start_fraction", 0.3
    )
    cfg.v1_final_reward_window = settings.get("final_reward_window", 10)
    if cfg.v1_tracking_style not in ("default", "dexx"):
        raise ValueError("Unknown tracking reward style")
    cfg.v1_joint_reference_residual_scale = settings.get("joint_reference_residual_scale")
    if (
        cfg.v1_joint_reference_residual_scale is not None
        and not 0 < cfg.v1_joint_reference_residual_scale <= 1
    ):
        raise ValueError("joint_reference_residual_scale must be in (0, 1]")
    cfg.observations = V1Observations()
    cfg.observations.policy.state_history.history_length = settings.get("history_length", 8)
    cfg.v1_stage = stage
    cfg.v1_log_dir = str(log_dir) if log_dir and settings.get("log_pattern_events", True) else None
    cfg.v1_pattern_weights = settings.get(
        "pattern_weights",
        [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0] if stage < 3 else [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0],
    )
    if stage < 3 and any(cfg.v1_pattern_weights[5:]):
        raise ValueError("Sparse object patterns require Stage 3")
    cfg.v1_schedule_ratios = settings.get("schedule_ratios", [1.0, 0.0, 0.0])
    cfg.v1_random_switch_probability = settings.get("random_switch_probability", 0.001)
    cfg.v1_min_switch_steps = settings.get("min_switch_steps", 15)
    cfg.v1_lookahead_steps = settings.get("lookahead_steps", 1)
    cfg.v1_object_goal_type = settings.get("object_goal_type", "trajectory_waypoint")
    if cfg.v1_object_goal_type not in ["trajectory_waypoint", "terminal_pose"]:
        raise ValueError("Unsupported object goal type")
    cfg.v1_trajectory_slip = bool(settings.get("trajectory_slip", False))
    cfg.v1_task_mode = settings.get("task_mode", "trajectory")
    if cfg.v1_task_mode not in ["trajectory", "hold", "rotation", "translation"]:
        raise ValueError("Unsupported task mode")
    cfg.v1_rotation_rad = settings.get("rotation_rad", 0.523599)
    cfg.v1_translation_m = settings.get("translation_m", [0.02, 0.0, 0.0])
    cfg.v1_object_goal_probability = settings.get(
        "object_goal_probability", 0.0 if stage == 1 else 1.0
    )
    if stage == 1 and cfg.v1_object_goal_probability:
        raise ValueError("Stage1 has no object goal reward")
    cfg.v1_grasp_library = settings.get("grasp_library")
    cfg.v1_symmetries = settings.get("object_symmetries", {})
    cfg.v1_tip_std = settings.get("tip_std_m", 0.04)
    cfg.v1_object_position_std = settings.get("object_position_std_m", 0.05)
    cfg.v1_object_rotation_std = settings.get("object_rotation_std_rad", 0.35)
    cfg.events.v1_patterns = EventTermCfg(func=reset_v1, mode="reset")
    cfg.rewards.hand_tracking = RewardTermCfg(
        func=hand_reward, weight=settings.get("hand_weight", 1.0)
    )
    cfg.rewards.object_tracking = None
    cfg.rewards.object_orientation = None
    cfg.rewards.wrist_tracking = None
    if "wrist_action_rate_weight" in settings:
        if not settings.get("wrist_residual") or settings["wrist_action_rate_weight"] >= 0:
            raise ValueError(
                "A wrist rate penalty requires wrist residual control and a negative weight"
            )
        hand_weight = cfg.rewards.action_rate.weight
        cfg.rewards.action_rate = None
        cfg.rewards.finger_action_rate = RewardTermCfg(
            func=action_group_rate_l2, weight=hand_weight, params={"start": 0, "stop": 22}
        )
        cfg.rewards.wrist_action_rate = RewardTermCfg(
            func=action_group_rate_l2,
            weight=settings["wrist_action_rate_weight"],
            params={"start": 22, "stop": 28},
        )
    cfg.rewards.joint_limit = RewardTermCfg(func=joint_limit_penalty, weight=-0.1)
    from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.control_adaptation import (
        configure_control_adaptation,
    )

    configure_control_adaptation(
        cfg,
        dr=settings.get("control_dr", True),
        wrist_residual=settings.get("wrist_residual", False),
        force_threshold_N=5.0 if stage >= 2 else None,
        wrist_translation_m=settings.get("wrist_translation_m", 0.03),
        wrist_rotation_rad=settings.get("wrist_rotation_rad", 0.15),
        dr_profile=settings.get("control_dr_profile"),
    )
    if settings.get("object_mass_dr_kg") is not None:
        from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.control_adaptation import (
            configure_object_mass_dr,
        )

        configure_object_mass_dr(cfg, settings["object_mass_dr_kg"])
    elif settings.get("dexcanvas_mass_dr_kg") is not None:
        from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.control_adaptation import (
            configure_dexcanvas_mass_dr,
        )

        configure_dexcanvas_mass_dr(cfg, settings["dexcanvas_mass_dr_kg"])
    fine_weight = float(settings.get("object_pose_fine_weight", 0.0))
    fine_position = float(settings.get("object_pose_fine_position_m", 0.03))
    fine_rotation = float(settings.get("object_pose_fine_rotation_rad", 0.5235987755982988))
    if not 0 <= fine_weight < float("inf") or not all(
        0 < x < float("inf") for x in (fine_position, fine_rotation)
    ):
        raise ValueError("Fine pose reward requires finite nonnegative weight and positive radii")
    if stage >= 2 and fine_weight:
        cfg.rewards.object_pose_fine = RewardTermCfg(
            func=object_pose_fine_reward,
            weight=fine_weight,
            params={"position_radius": fine_position, "rotation_radius": fine_rotation},
        )
    if stage >= 2:
        if settings.get("final_object_reward", False):
            cfg.rewards.final_object = RewardTermCfg(func=final_object_reward, weight=1.0)
        cfg.rewards.object_tracking = RewardTermCfg(
            func=object_position_reward, weight=settings.get("object_position_weight", 4.0)
        )
        cfg.rewards.object_orientation = RewardTermCfg(
            func=object_orientation_reward, weight=settings.get("object_rotation_weight", 1.0)
        )
        cfg.rewards.object_progress = RewardTermCfg(
            func=progress_reward, weight=settings.get("object_progress_weight", 1.0)
        )
        cfg.rewards.bounded_contact_force = RewardTermCfg(
            func=contact_reward, weight=settings.get("force_weight", 0.1)
        )
        cfg.rewards.retention = RewardTermCfg(
            func=retention_reward, weight=settings.get("retention_weight", 0.1)
        )
        cfg.rewards.drop = RewardTermCfg(
            func=drop_penalty, weight=-settings.get("drop_weight", 1.0)
        )
        cfg.rewards.penetration = RewardTermCfg(
            func=penetration_penalty, weight=-settings.get("penetration_weight", 0.1)
        )
        cfg.rewards.slip = RewardTermCfg(
            func=slip_penalty, weight=-settings.get("slip_weight", 0.1)
        )
        if settings.get("goal_lift_hold_weight", 0.0):
            cfg.rewards.goal_lift_hold = RewardTermCfg(
                func=goal_lift_hold_reward, weight=float(settings["goal_lift_hold_weight"])
            )
    else:
        # Keep object filters for recording, although no object reward is active.
        for f in FINGERS:
            getattr(cfg.scene, "actor_tactile_" + f).filter_prim_paths_expr = [
                "{ENV_REGEX_NS}/Object"
            ]
    reward_mode = settings.get("reward_mode", "standard")
    if reward_mode not in ("standard", "object_only", "mixed_goal"):
        raise ValueError("reward_mode must be standard, object_only or mixed_goal")
    cfg.v1_reward_mode = reward_mode
    if reward_mode == "object_only":
        if stage < 2:
            raise ValueError("Object-only reward requires an object-goal training stage")
        keep = {"object_tracking", "object_orientation", "object_pose_fine", "final_object"}
        for name, term in list(vars(cfg.rewards).items()):
            if isinstance(term, RewardTermCfg) and name not in keep:
                setattr(cfg.rewards, name, None)
    elif reward_mode == "mixed_goal":
        if stage < 2:
            raise ValueError("Mixed goal reward requires an object-goal training stage")
        cfg.rewards.hand_tracking = RewardTermCfg(
            func=free_hand_reward, weight=float(settings.get("free_hand_weight", 1.0))
        )
        cfg.rewards.object_tracking = RewardTermCfg(
            func=terminal_goal_position_reward,
            weight=float(settings.get("object_position_weight", 4.0)),
        )
        cfg.rewards.object_orientation = RewardTermCfg(
            func=terminal_goal_orientation_reward,
            weight=float(settings.get("object_rotation_weight", 1.0)),
        )
        cfg.rewards.object_progress = None
        cfg.rewards.final_object = None
    if settings.get("release_hand_contact_rewards", {}).get("enabled", False):
        from .release_reward_adapter import configure as configure_release_rewards

        configure_release_rewards(cfg, settings, log_dir)
    return 113 * settings.get("history_length", 8) + GOAL_WIDTH, 155 + GOAL_WIDTH
