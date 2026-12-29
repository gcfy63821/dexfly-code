"""Tracking observation adapter over the unchanged release environment and rewards."""

import torch
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_angle_axis, quat_mul

from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.tactile_pattern_teacher import (
    tactile_actor_state,
)

from .environment import _init, _object_state, configure_v1, v1_critic
from .geometry import intrinsic_xyz_quaternion, relative_pose
from .schema import GOAL_WIDTH
from .tracking_reference import (
    REF_DIM,
    actor_current_reference,
    actor_goal_reference,
    build_bank,
    critic_contact_goal_reference,
    pack_reference,
    reference_batch,
    rotation_6d,
)


def _bank(env):
    _init(env)
    if not hasattr(env, "tracking_bank"):
        env.tracking_bank = build_bank(env.command_manager.get_term("reference"), env.v1_fk)
    return env.tracking_bank


def _ensure_contact_goal_state(env):
    # Isaac Lab evaluates observations once while constructing the manager,
    # before reset-mode events have run. Seed the tensors here; reset will
    # resample them through the configured event before the first action.
    if getattr(env.cfg, "tracking_actor_contact_goal_only", False) and not hasattr(
        env, "_tracking_contact_goal_points"
    ):
        reset_tracking_contact_goal(env, None)


def tracking_reference(env):
    if getattr(env.cfg, "tracking_button_teacher_events", None) and not hasattr(
        env, "button_training_editor"
    ):
        _bank(env)
        from dexfly_training.hoi.reference_editor.training_adapter import (
            BatchedButtonTeacher,
        )

        if getattr(env.cfg, "tracking_restored_button_settings", None):
            from dexfly_training.hoi.reference_editor.restored_training import (
                RestoredButtonTeacher,
            )

            env.button_training_editor = RestoredButtonTeacher(
                env, env.cfg.tracking_restored_button_settings
            )
        else:
            env.button_training_editor = BatchedButtonTeacher(
                env,
                env.cfg.tracking_button_teacher_events,
                env.cfg.tracking_button_teacher_probabilities,
                env.cfg.tracking_button_teacher_delay_max_s,
                env.cfg.tracking_button_teacher_hold_max_s,
                env.cfg.tracking_button_teacher_warmup_steps,
                env.cfg.tracking_button_teacher_ramp_steps,
            )
    editor = getattr(env, "button_reference_editor", None)
    if editor is not None:
        if hasattr(editor, "packet"):
            return editor.packet()
        if editor.cached_packet is None:
            raise RuntimeError("Update button editor after reset before observations")
        return editor.cached_packet
    bank = _bank(env)
    cmd = env.command_manager.get_term("reference")
    anchor = None
    if getattr(env.cfg, "tracking_no_wrist_xyz", False):
        anchor = (
            cmd.robot.data.body_pos_w[:, env.v1_palm_id] - env.scene.env_origins,
            cmd.robot.data.body_quat_w[:, env.v1_palm_id][:, [1, 2, 3, 0]],
        )
    features, mask, valid = reference_batch(
        cmd, bank, env.cfg.tracking_frames, env.cfg.tracking_spacing_s, actual_palm=anchor
    )
    return pack_reference(features, mask, valid)


def tracking_actor_reference(env):
    packed = tracking_reference(env)
    _ensure_contact_goal_state(env)
    if (
        getattr(env.cfg, "tracking_actor_goal_only", False)
        or getattr(env.cfg, "tracking_actor_seed_goal_only", False)
        or getattr(env.cfg, "tracking_actor_contact_goal_only", False)
    ):
        cmd = env.command_manager.get_term("reference")
        episode = cmd.env_episode
        end = cmd.valid_steps[episode] - 1
        wrist = cmd.spatial_wrist(cmd.ref_wrist[episode, cmd.time_step])
        palm = wrist[:, :3] + wrist.new_tensor([0.0, 0.0, 0.2])
        target = relative_pose(
            palm,
            intrinsic_xyz_quaternion(wrist[:, 3:]),
            cmd.spatial_position(cmd.ref_object_pos[episode, end]),
            cmd.spatial_orientation(cmd.ref_object_quat[episode, end])[:, [1, 2, 3, 0]],
        )
        terminal = torch.cat((target[:, :3] / 0.2, rotation_6d(target[:, 3:])), dim=-1)
        seed = None
        if getattr(env.cfg, "tracking_actor_seed_goal_only", False):
            bounds = cmd.robot.data.soft_joint_pos_limits[0, cmd.hand_ids]
            seed = (cmd.q_seed[episode] - bounds.mean(-1)) / (
                (bounds[:, 1] - bounds[:, 0]) / 2
            ).clamp_min(1e-6)
        points = normals = contact_mask = None
        if getattr(env.cfg, "tracking_actor_contact_goal_only", False):
            points = env._tracking_contact_goal_points
            normals = env._tracking_contact_goal_normals
            contact_mask = env._tracking_contact_goal_mask
        return actor_goal_reference(
            packed,
            env.cfg.tracking_frames,
            cmd.object_present,
            terminal,
            seed,
            points,
            normals,
            contact_mask,
        )
    if getattr(env.cfg, "tracking_actor_current_only", False):
        return actor_current_reference(packed, env.cfg.tracking_frames)
    return packed


def tracking_critic_reference(env):
    """Keep the full privileged trajectory and expose the sampled contact command."""
    packed = tracking_reference(env)
    _ensure_contact_goal_state(env)
    if getattr(env.cfg, "tracking_actor_contact_goal_only", False):
        packed = critic_contact_goal_reference(
            packed,
            env.cfg.tracking_frames,
            env._tracking_contact_goal_points,
            env._tracking_contact_goal_normals,
            env._tracking_contact_goal_mask,
        )
    return packed


def tracking_actual_object(env):
    _init(env)
    cmd = env.command_manager.get_term("reference")
    pose, twist = _object_state(env)
    present = cmd.object_present[:, None]
    if getattr(env.cfg, "tracking_object_pose_dr", None):
        pose, twist = _observed_object_state(env, pose, twist)
    state = torch.cat(
        (pose[:, :3] / 0.2, rotation_6d(pose[:, 3:]), twist[:, :3] / 0.5, twist[:, 3:] / 5.0), -1
    )
    return torch.cat((torch.where(present, state, 0.0), present.to(state.dtype)), -1)


def reset_tracking_pose_observation(env, env_ids):
    n = env.num_envs
    device = env.device
    if not hasattr(env, "_tracking_pose_valid"):
        env._tracking_pose_valid = torch.zeros(n, device=device, dtype=torch.bool)
        env._tracking_pose_bias_pos = torch.zeros(n, 3, device=device)
        env._tracking_pose_bias_rot = torch.zeros(n, 3, device=device)
        env._tracking_pose_last_good = torch.zeros(n, 13, device=device)
        env._tracking_pose_queue = torch.zeros(
            n, env.cfg.tracking_object_pose_dr["latency_steps"] + 1, 13, device=device
        )
        env._tracking_pose_generation = 0
    ids = torch.arange(n, device=device) if env_ids is None else env_ids
    dr = env.cfg.tracking_object_pose_dr
    env._tracking_pose_valid[ids] = False
    # Advanced indexing returns a copy: randomize then assign back to the buffer.
    env._tracking_pose_bias_pos[ids] = torch.empty(len(ids), 3, device=device).uniform_(
        -dr["bias_pos_m"], dr["bias_pos_m"]
    )
    env._tracking_pose_bias_rot[ids] = torch.randn(len(ids), 3, device=device) * dr["bias_rot_rad"]
    env._tracking_pose_generation += 1
    env._tracking_pose_cache_key = None


def _observed_object_state(env, pose, twist):
    if not hasattr(env, "_tracking_pose_valid"):
        reset_tracking_pose_observation(env, None)
    key = (env.common_step_counter, env._tracking_pose_generation)
    if getattr(env, "_tracking_pose_cache_key", None) == key:
        return env._tracking_pose_cache
    dr = env.cfg.tracking_object_pose_dr
    pos = pose[:, :3] + env._tracking_pose_bias_pos + torch.randn_like(pose[:, :3]) * dr["noise_pos_m"]
    rv = env._tracking_pose_bias_rot + torch.randn_like(pose[:, :3]) * dr["noise_rot_rad"]
    angle = rv.norm(dim=-1)
    quat = quat_mul(quat_from_angle_axis(angle, rv / angle[:, None].clamp_min(1e-8)), pose[:, 3:])
    noisy = torch.cat((pos, quat, twist), -1)
    # New episodes are warm-filled with their current measurement; old episodes use a FIFO.
    env._tracking_pose_queue[~env._tracking_pose_valid] = noisy[~env._tracking_pose_valid, None, :]
    # A dropped first frame must not reuse another episode's object measurement.
    env._tracking_pose_last_good[~env._tracking_pose_valid] = noisy[~env._tracking_pose_valid]
    env._tracking_pose_valid[:] = True
    env._tracking_pose_queue = torch.roll(env._tracking_pose_queue, 1, dims=1)
    env._tracking_pose_queue[:, 0] = noisy
    delayed = env._tracking_pose_queue[:, -1]
    keep = torch.rand(env.num_envs, device=env.device) >= dr["dropout"]
    observed = torch.where(keep[:, None], delayed, env._tracking_pose_last_good)
    env._tracking_pose_last_good[:] = observed
    env._tracking_pose_cache_key = key
    env._tracking_pose_cache = (observed[:, :7], observed[:, 7:])
    return env._tracking_pose_cache


def tracking_tactile_state(env):
    frame = tactile_actor_state(env)
    if getattr(env.cfg, "tracking_no_wrist_xyz", False):
        from .tracking_observation import without_wrist_xyz

        frame = without_wrist_xyz(frame)
    elif getattr(env.cfg, "tracking_no_wrist_xy", False):
        from .tracking_observation import without_wrist_xy

        frame = without_wrist_xy(frame)
    return frame


def tracking_privileged(env):
    # Existing privileged measured state, without the old command goal packet.
    state = v1_critic(env)[:, :-GOAL_WIDTH]
    # The privileged vector repeats raw wrist q/dq after66 hand/action fields.
    if getattr(env.cfg, "tracking_no_wrist_xyz", False):
        state = torch.cat((state[:, :66], state[:, 69:]), -1)
    elif getattr(env.cfg, "tracking_no_wrist_xy", False):
        state = torch.cat((state[:, :66], state[:, 68:]), -1)
    return state


@configclass
class TrackingPolicyObservations(ObservationGroupCfg):
    state_history = ObservationTermCfg(
        func=tracking_tactile_state, history_length=8, flatten_history_dim=True
    )
    actual_object = ObservationTermCfg(func=tracking_actual_object)
    reference = ObservationTermCfg(func=tracking_actor_reference)

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False


@configclass
class TrackingCriticObservations(ObservationGroupCfg):
    state_history = ObservationTermCfg(
        func=tracking_tactile_state, history_length=8, flatten_history_dim=True
    )
    actual_object = ObservationTermCfg(func=tracking_actual_object)
    privileged = ObservationTermCfg(func=tracking_privileged)
    reference = ObservationTermCfg(func=tracking_critic_reference)

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False


@configclass
class TrackingObservations:
    policy = TrackingPolicyObservations()
    critic = TrackingCriticObservations()


def reset_tracking_contact_goal(env, env_ids):
    """Sample a verified object-local contact command once per episode."""
    n = env.num_envs
    device = env.device
    patterns = env.cfg.tracking_contact_goal_patterns
    ids = (
        torch.arange(n, device=device)
        if env_ids is None
        else torch.as_tensor(env_ids, device=device, dtype=torch.long)
    )
    fixed = env.cfg.tracking_contact_goal_fixed_id
    if fixed is None:
        pattern_ids = torch.randint(len(patterns), (len(ids),), device=device)
    else:
        pattern_ids = torch.full((len(ids),), int(fixed), device=device, dtype=torch.long)
    if not hasattr(env, "_tracking_contact_goal_id"):
        env._tracking_contact_goal_id = torch.full((n,), -1, device=device, dtype=torch.long)
        env._tracking_contact_goal_points = torch.zeros(n, 5, 3, device=device)
        env._tracking_contact_goal_normals = torch.zeros(n, 5, 3, device=device)
        env._tracking_contact_goal_mask = torch.zeros(n, 5, device=device, dtype=torch.bool)
        env._tracking_contact_goal_radius = torch.full((n, 5), 0.012, device=device)
    env._tracking_contact_goal_id[ids] = pattern_ids
    for pattern_id, pattern in enumerate(patterns):
        selected = ids[pattern_ids == pattern_id]
        if not len(selected):
            continue
        env._tracking_contact_goal_points[selected] = torch.as_tensor(
            pattern["points_m"], device=device
        )
        env._tracking_contact_goal_normals[selected] = torch.as_tensor(
            pattern["normals"], device=device
        )
        env._tracking_contact_goal_mask[selected] = torch.as_tensor(pattern["mask"], device=device)
        env._tracking_contact_goal_radius[selected] = float(pattern["radius_m"])


def _load_contact_goal_patterns(path):
    import json
    from pathlib import Path

    from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.tactile_pattern_teacher import (
        FINGERS,
    )

    data = json.loads(Path(path).read_text())
    patterns = []
    seen = set()
    for item in data.get("patterns", []):
        goal_id = item.get("id")
        if not isinstance(goal_id, str) or not goal_id or goal_id in seen:
            raise ValueError("Contact goal ids must be unique nonempty strings")
        seen.add(goal_id)
        points = torch.as_tensor(item["points_m"], dtype=torch.float32)
        normals = torch.as_tensor(item["normals"], dtype=torch.float32)
        required = item.get("required_fingers", [])
        if (
            points.shape != (5, 3)
            or normals.shape != (5, 3)
            or not torch.isfinite(points).all()
            or not torch.isfinite(normals).all()
        ):
            raise ValueError(
                f"{goal_id}: contact points/normals must be finite [5,3] object-local values"
            )
        if not required or len(set(required)) != len(required) or set(required) - set(FINGERS):
            raise ValueError(f"{goal_id}: required finger names are invalid")
        mask = torch.tensor([finger in required for finger in FINGERS], dtype=torch.bool)
        lengths = normals.norm(dim=-1)
        if not torch.allclose(lengths[mask], torch.ones_like(lengths[mask]), atol=1e-3, rtol=0):
            raise ValueError(f"{goal_id}: required contact normals must be unit vectors")
        radius = float(item["radius_m"])
        if not 0 < radius <= 0.05:
            raise ValueError(f"{goal_id}: contact radius must be in (0, 5cm]")
        patterns.append(
            {
                "id": goal_id,
                "points_m": points.tolist(),
                "normals": normals.tolist(),
                "mask": mask.tolist(),
                "radius_m": radius,
            }
        )
    if len(patterns) < 2:
        raise ValueError("Contact-goal teacher needs at least two verified command patterns")
    return patterns


def configure_tracking(cfg, settings, log_dir=None):
    configure_v1(cfg, settings, log_dir)
    button = settings.get("button_teacher")
    if button and "mode" in button:
        from dexfly_training.hoi.reference_editor.command_timed import validate_mode

        validate_mode(button["mode"])
        if button["mode"] == "original":
            button = None
    if button:
        if button.get("mode") == "command_timed":
            cfg.tracking_restored_button_settings = dict(button)
        cfg.tracking_button_teacher_events = str(button["event_manifest"])
        cfg.tracking_button_teacher_probabilities = button.get(
            "probabilities", [0.30, 0.15, 0.35, 0.20]
        )
        cfg.tracking_button_teacher_delay_max_s = float(button.get("delay_max_s", 2.0))
        cfg.tracking_button_teacher_hold_max_s = float(button.get("hold_max_s", 6.0))
        if button.get("mode") == "command_timed":
            cfg.tracking_button_teacher_delay_max_s = (
                int(button["delay_max_frames"]) * cfg.decimation * cfg.sim.dt
            )
            cfg.tracking_button_teacher_hold_max_s = (
                int(button["hold_frames"]) * cfg.decimation * cfg.sim.dt
            )
        cfg.tracking_button_hold_editable_only = bool(button.get("hold_editable_only", False))
        cfg.tracking_button_teacher_warmup_steps = int(button.get("warmup_updates", 0)) * int(
            settings.get("ppo", {}).get("num_steps_per_env", 32)
        )
        cfg.tracking_button_teacher_ramp_steps = int(button.get("ramp_updates", 0)) * int(
            settings.get("ppo", {}).get("num_steps_per_env", 32)
        )
        from dexfly_training.hoi.reference_editor.contacts import (
            configure_support_sensor,
        )

        configure_support_sensor(cfg)
        cfg.episode_length_s += (
            cfg.tracking_button_teacher_delay_max_s + cfg.tracking_button_teacher_hold_max_s + 10.0
        )
    hold_max_s = float(settings.get("terminal_hold_max_s", 0.0))
    if hold_max_s < 0 or hold_max_s > 6.0:
        raise ValueError("terminal_hold_max_s must be in [0, 6]")
    if hold_max_s:
        cfg.commands.reference.hold_steps_max = round(hold_max_s / (cfg.sim.dt * cfg.decimation))
        cfg.episode_length_s += hold_max_s + 2 * cfg.sim.dt * cfg.decimation
    pose_dr = settings.get("object_pose_dr")
    if pose_dr:
        cfg.tracking_object_pose_dr = {
            "noise_pos_m": float(pose_dr.get("noise_pos_m", 0.008)),
            "noise_rot_rad": float(pose_dr.get("noise_rot_rad", 0.06)),
            "bias_pos_m": float(pose_dr.get("bias_pos_m", 0.05)),
            "bias_rot_rad": float(pose_dr.get("bias_rot_rad", 0.05)),
            "latency_steps": int(pose_dr.get("latency_steps", 2)),
            "dropout": float(pose_dr.get("dropout", 0.02)),
        }
        if (
            any(
                cfg.tracking_object_pose_dr[k] < 0
                for k in ("noise_pos_m", "noise_rot_rad", "bias_pos_m", "bias_rot_rad")
            )
            or not 0 <= cfg.tracking_object_pose_dr["dropout"] < 1
            or not 0 <= cfg.tracking_object_pose_dr["latency_steps"] <= 3
        ):
            raise ValueError("Invalid object pose DR")
        cfg.events.tracking_pose_reset = EventTermCfg(func=reset_tracking_pose_observation, mode="reset")
    if settings.get("wrist_residual"):
        raise ValueError("Tracking V1 keeps the release recorded-wrist driver and 22 finger actions")
    architecture = settings["tracking"]
    cfg.tracking_frames = int(architecture.get("future_frames", 6))
    cfg.tracking_spacing_s = float(architecture.get("future_spacing_s", 0.1))
    if cfg.tracking_frames < 1 or cfg.tracking_spacing_s <= 0:
        raise ValueError("Positive future frames and spacing required")
    if settings.get("task_mode", "trajectory") != "trajectory":
        raise ValueError("Tracking robot reference V1 supports trajectory mode")
    cfg.tracking_no_wrist_xyz = bool(architecture.get("no_wrist_xyz", False))
    cfg.tracking_no_wrist_xy = bool(architecture.get("no_wrist_xy", False))
    cfg.tracking_actor_current_only = bool(settings.get("actor_current_reference_only", False))
    cfg.tracking_actor_goal_only = bool(settings.get("actor_goal_reference_only", False))
    cfg.tracking_actor_seed_goal_only = bool(settings.get("actor_seed_goal_reference_only", False))
    cfg.tracking_actor_contact_goal_only = bool(settings.get("actor_contact_goal_only", False))
    if cfg.tracking_actor_goal_only and cfg.tracking_actor_seed_goal_only:
        raise ValueError("Choose goal-only or static-seed goal reference")
    contact_file = settings.get("contact_goals_file")
    if contact_file:
        if (
            not cfg.tracking_actor_goal_only
            or cfg.tracking_actor_seed_goal_only
            or not cfg.tracking_actor_contact_goal_only
        ):
            raise ValueError(
                "Contact-goal teacher requires goal-only reference with contact-goal input and no seed"
            )
        cfg.tracking_contact_goal_patterns = _load_contact_goal_patterns(contact_file)
        if cfg.tracking_frames < 2:
            raise ValueError("Contact-goal tokens need at least two Tracking reference slots")
        cfg.tracking_contact_goal_fixed_id = settings.get("contact_goal_fixed_id")
        if cfg.tracking_contact_goal_fixed_id is not None and not 0 <= int(
            cfg.tracking_contact_goal_fixed_id
        ) < len(cfg.tracking_contact_goal_patterns):
            raise ValueError("contact_goal_fixed_id is outside the verified goal list")
        cfg.events.tracking_contact_goal_reset = EventTermCfg(
            func=reset_tracking_contact_goal, mode="reset"
        )
    elif cfg.tracking_actor_contact_goal_only:
        raise ValueError("actor_contact_goal_only requires contact_goals_file")
    cfg.observations = TrackingObservations()
    for group in [cfg.observations.policy, cfg.observations.critic]:
        group.state_history.history_length = settings.get("history_length", 8)
    state_width = (
        110 if cfg.tracking_no_wrist_xyz else 111 if cfg.tracking_no_wrist_xy else 113
    ) * settings.get("history_length", 8) + 16
    ref_width = cfg.tracking_frames * (2 * REF_DIM + 1)
    if contact_file:
        from isaaclab.managers import RewardTermCfg

        from .environment import tracking_contact_goal_reward

        cfg.rewards.contact_goal_region = RewardTermCfg(
            func=tracking_contact_goal_reward,
            weight=float(settings.get("contact_goal_reward_weight", 4.0)),
        )
    if button and button.get("mode") != "command_timed":
        from dexfly_training.hoi.reference_editor.training_reward_adapter import (
            configure as configure_button_rewards,
        )

        configure_button_rewards(cfg, settings)
    return state_width + ref_width, state_width + (
        152 if cfg.tracking_no_wrist_xyz else 153 if cfg.tracking_no_wrist_xy else 155
    ) + ref_width
