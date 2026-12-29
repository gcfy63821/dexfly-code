"""Evaluate a DexFly teacher on fixed hand-object references in Isaac Lab."""

import argparse
import csv
import json
import os
from pathlib import Path

from isaaclab.app import AppLauncher
from dexfly_training.checkpoint_io import teacher_agent, teacher_settings

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--sequences", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument(
    "--reference-replay",
    action="store_true",
    help="Diagnostic direct reference hand commands through the same actuators; not policy evaluation",
)
p.add_argument("--record", action="store_true")
p.add_argument("--pattern-switch", action="store_true")
p.add_argument("--unseen-mask", action="store_true")
p.add_argument("--control-dr", action="store_true")
p.add_argument(
    "--patterns",
    nargs="+",
    choices=["full_joint", "partial_joint", "full_tip", "partial_tip", "joint_tip"],
    help="Evaluate selected trained command patterns; default is all stage patterns",
)
p.add_argument("--evaluation-seed", type=int, default=14)
p.add_argument(
    "--compact-record",
    action="store_true",
    help="Omit high-dimensional observation/goal arrays from recordings",
)
p.add_argument("--no-training-spatial-augmentation", action="store_true")
p.add_argument(
    "--support-surface",
    action="store_true",
    help="Enable the reference support plate for table-top evaluation",
)
p.add_argument(
    "--spatial-test-translation-m",
    type=float,
    nargs=3,
    help="Evaluation-only shared hand/object translation half-ranges; overrides training curriculum",
)
p.add_argument(
    "--spatial-test-yaw-deg",
    type=float,
    default=0.0,
    help="Evaluation-only shared hand/object yaw half-range",
)
p.add_argument(
    "--robot-usd",
    type=Path,
    help="Mounted path to the same robot asset used by the checkpoint",
)
p.add_argument(
    "--current-frame-only",
    action="store_true",
    help="Mask future slots of a trained Tracking checkpoint without changing its shape",
)
p.add_argument(
    "--freeze-latent",
    action="store_true",
    help="Diagnostic Tracking latent fixed at episode start; actual feedback remains live",
)
p.add_argument("--initial-object-xy-m", type=float, default=0.0)
p.add_argument("--initial-object-yaw-rad", type=float, default=0.0)
p.add_argument("--friction-scale", type=float, default=1.0)
p.add_argument(
    "--push-force-N",
    type=float,
    default=0.0,
    help="World +X force on object, applied through simulator at specified time",
)
p.add_argument("--push-time-s", type=float, default=1.0)
p.add_argument("--push-duration-s", type=float, default=0.1)
p.add_argument(
    "--small-gpu-scene",
    action="store_true",
    help="Reduce PhysX buffer reservations for up to 32 GPU scenes",
)
AppLauncher.add_app_launcher_args(p)
p.set_defaults(headless=True)
a = p.parse_args()
from dexfly_training.hoi.data.reference_dataset import read_manifest

keys = read_manifest(a.sequences)
settings = teacher_settings(a.checkpoint)
stage = dict(settings["stage"])
stage.pop("button_teacher", None)
if a.support_surface:
    stage["support_surface"] = True
stage["control_dr"] = a.control_dr
stage["grasp_library"] = None
stage["object_pose_dr"] = None
stage["wrist_offset"] = {"probability": 0.0}
if not a.control_dr:
    stage.pop("dexcanvas_mass_dr_kg", None)
    stage.pop("object_mass_dr_kg", None)
if a.no_training_spatial_augmentation:
    stage["spatial_augmentation"] = {"translation_m": [0.0, 0.0, 0.0], "yaw_rad": 0.0}
if a.spatial_test_translation_m is not None or a.spatial_test_yaw_deg:
    import math

    translation = a.spatial_test_translation_m or [0.0, 0.0, 0.0]
    if (
        any(not math.isfinite(x) or x < 0 for x in translation)
        or not math.isfinite(a.spatial_test_yaw_deg)
        or a.spatial_test_yaw_deg < 0
    ):
        p.error("Spatial test half-ranges must be finite and nonnegative")
    stage["spatial_augmentation"] = {
        "translation_m": translation,
        "yaw_rad": math.radians(a.spatial_test_yaw_deg),
        "curriculum_start_steps": 0,
        "curriculum_ramp_steps": 0,
    }
if a.robot_usd:
    settings["robot_usd"] = str(a.robot_usd.resolve())
stage["schedule_ratios"] = [0.0, 0.0, 1.0] if a.pattern_switch else [1.0, 0.0, 0.0]
if a.pattern_switch:
    stage.update(random_switch_probability=0.05, min_switch_steps=15)
os.environ["SHARPA_MIXED_REFERENCE_FILE"] = str(a.sequences.resolve())
os.environ["SHARPA_SEQUENCE_FILE"] = str(a.sequences.resolve())
os.environ.setdefault(
    "SHARPA_DATA_ROOT", str(Path(__file__).resolve().parents[2] / "data")
)
os.environ["SHARPA_WRIST_RANDOM"] = "0"
app = AppLauncher(a)
try:
    if stage.get("local_asset_fastpath", False):
        from isaaclab.sim.spawners.from_files import from_files as usd_spawner

        original_usd_check = usd_spawner.check_usd_path_with_timeout

        def check_local_or_remote_usd(usd_path, *args, **kwargs):
            return (
                True
                if os.path.isfile(usd_path)
                else original_usd_check(usd_path, *args, **kwargs)
            )

        usd_spawner.check_usd_path_with_timeout = check_local_or_remote_usd
        print("[Assets] local USD existence fast path enabled", flush=True)
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import parse_env_cfg

    import dexfly_training.hoi.tasks  # noqa: F401 -- register Isaac Lab environments
    from dexfly_training.hoi.control.environment import (
        _contact,
        _object_state,
        configure_v1,
        goals,
        object_angle,
        penetration_penalty,
    )
    from dexfly_training.hoi.control.patterns import PATTERNS
    from dexfly_training.hoi.control.policy import V1OnPolicyRunner
    from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.contact_teacher import (
        configure_contact_teacher,
    )

    torch.set_num_threads(1)
    cfg = parse_env_cfg("Sharpa-Hand-Local-v0", device=a.device, num_envs=len(keys))
    configure_contact_teacher(
        cfg, None, settings["robot_usd"], settings, physical_reset=True
    )
    tracking = stage.get("tracking")
    if tracking:
        from dexfly_training.hoi.control.tracking_environment import configure_tracking
        from dexfly_training.hoi.control.tracking_policy import TrackingOnPolicyRunner

        configure_tracking(cfg, stage)
        if getattr(cfg, "tracking_object_pose_dr", None):
            raise RuntimeError("Evaluation must disable object pose observation DR")
        print("[EVAL] object_pose_observation_dr=OFF", flush=True)
    else:
        configure_v1(cfg, stage)
    if a.evaluation_seed is not None:
        cfg.seed = a.evaluation_seed
    if (a.current_frame_only or a.freeze_latent) and not tracking:
        raise ValueError("Latent/current-only diagnostics require Tracking")
    cfg.tracking_current_only = a.current_frame_only
    if (
        min(
            a.initial_object_xy_m,
            a.initial_object_yaw_rad,
            a.push_force_N,
            a.push_time_s,
        )
        < 0
        or a.friction_scale <= 0
        or a.push_duration_s <= 0
    ):
        raise ValueError("Invalid perturbation parameters")
    cfg.commands.reference.object_pos_noise = a.initial_object_xy_m
    cfg.commands.reference.object_pos_noise_probability = 1.0
    cfg.commands.reference.object_yaw_noise = a.initial_object_yaw_rad
    cfg.commands.reference.random_start = False
    for name in ["reference_done", "time_out", "dropped"]:
        if hasattr(cfg.terminations, name):
            setattr(cfg.terminations, name, None)
    from dexfly_training.hoi.control.auxiliary_objects import (
        configure_auxiliary_objects,
    )

    configure_auxiliary_objects(cfg)
    if stage.get("current_contacts_only"):
        from dexfly_training.contact_sampling import current_contacts_only

        print(
            f"[Evaluation] current-force sensors={len(current_contacts_only(cfg.scene))}",
            flush=True,
        )
    if a.small_gpu_scene:
        if len(keys) > 32 or not str(a.device).startswith("cuda"):
            p.error("--small-gpu-scene expects 1–32 GPU scenes")
        physx = cfg.sim.physx
        physx.gpu_max_rigid_contact_count = 2**17
        physx.gpu_max_rigid_patch_count = 2**16
        physx.gpu_found_lost_pairs_capacity = 2**16
        physx.gpu_found_lost_aggregate_pairs_capacity = 2**18
        physx.gpu_total_aggregate_pairs_capacity = 2**16
        physx.gpu_max_soft_body_contacts = 2**12
        physx.gpu_max_particle_contacts = 2**12
    env = gym.make("Sharpa-Hand-Local-v0", cfg=cfg).unwrapped
    env.reset()
    cmd = env.command_manager.get_term("reference")
    from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.hand_local_env_cfg import (
        verify_object_assignment,
    )

    mass_errors = verify_object_assignment(env)
    if mass_errors:
        raise ValueError(mass_errors)
    actual_masses_kg = (
        env.scene["object"].root_physx_view.get_masses().sum(-1).cpu().tolist()
    )
    print("[EvaluationMass] actual PhysX kg:", actual_masses_kg, flush=True)
    env.scene["robot"].write_joint_limits_to_sim(
        torch.tensor([[[-314.159, 314.159]] * 3], device=env.device)
        .expand(env.num_envs, -1, -1)
        .contiguous(),
        joint_ids=cmd.wrist_ids[3:],
    )
    wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
    agent_config = teacher_agent(a.checkpoint)
    runner_class = TrackingOnPolicyRunner if tracking else V1OnPolicyRunner
    if stage.get("sapg"):
        from dexfly_training.hoi.control.tracking_sapg import TrackingSAPGRunner

        runner_class = TrackingSAPGRunner
        agent_config["sapg"] = stage["sapg"]
        print(
            "[Evaluation] SAPG deterministic leader group 0; no follower sampling",
            flush=True,
        )
    runner = runner_class(wrapped, agent_config, log_dir=None, device=a.device)
    runner.load(str(a.checkpoint), load_optimizer=False, map_location=a.device)
    if a.friction_scale != 1:
        view = env.scene["object"].root_physx_view
        material = view.get_material_properties().clone()
        material[..., :2] *= a.friction_scale
        view.set_material_properties(
            material, torch.arange(env.num_envs, dtype=torch.int32)
        )
    if tracking:
        runner.alg.policy.actor.freeze_latent = a.freeze_latent
    policy_device = a.device
    policy = runner.get_inference_policy(device=policy_device)
    print(
        f"[Evaluation] simulator={env.device} policy={next(runner.alg.policy.parameters()).device}",
        flush=True,
    )
    a.output.mkdir(parents=True, exist_ok=True)
    rows = []
    patterns = a.patterns or (PATTERNS[:5] if stage["stage"] < 3 else PATTERNS)
    with torch.inference_mode():
        for pattern in patterns:
            pattern_id = PATTERNS.index(pattern)
            if tracking:
                runner.alg.policy.actor.fixed_latent = None
            if a.spatial_test_translation_m is not None or a.spatial_test_yaw_deg:
                # Model construction consumes a different number of RNG draws across architectures.
                # Reset before sampling transforms so paired models receive identical test scenes.
                torch.manual_seed(a.evaluation_seed)
            wrapped.reset()
            available = cmd.object_present.clone()
            env.v1_pattern_ids.fill_(pattern_id)
            if pattern_id >= 5:
                env.v1_pattern_ids[~available] = 0
            env.v1_object_goal_valid = available & (stage["stage"] >= 2)
            if a.unseen_mask:
                env.v1_custom_masks = (
                    torch.zeros(
                        (env.num_envs, 22), device=env.device, dtype=torch.bool
                    ),
                    torch.zeros((env.num_envs, 5), device=env.device, dtype=torch.bool),
                )
                env.v1_custom_masks[0][:, [13, 17]] = True
                env.v1_custom_masks[1][:, 4] = True
            env.v1_reset_generation += 1
            env.observation_manager.reset()
            obs = wrapped.get_observations()
            accum = torch.zeros((env.num_envs, 15), device=env.device)
            counts = torch.zeros(env.num_envs, device=env.device)
            records = []
            force_peaks = torch.zeros((env.num_envs, 2), device=env.device)
            from dexfly_training.hoi.control.environment import (
                _object_contact_by_finger,
            )

            def capture(observation, step_return=None):
                g = goals(env)
                robot = cmd.robot
                palm = env.v1_palm_id
                obj = env.scene["object"].data
                cpu = lambda value: value.detach().cpu().numpy()
                frame = {
                    "actual_q": cpu(robot.data.joint_pos[:, cmd.hand_ids]),
                    "actual_wrist_q": cpu(robot.data.joint_pos[:, cmd.wrist_ids]),
                    "actual_palm_xyz_wxyz": cpu(
                        torch.cat(
                            (
                                robot.data.body_pos_w[:, palm] - env.scene.env_origins,
                                robot.data.body_quat_w[:, palm],
                            ),
                            -1,
                        )
                    ),
                    "actual_object_xyz_wxyz": cpu(
                        torch.cat(
                            (obj.root_pos_w - env.scene.env_origins, obj.root_quat_w),
                            -1,
                        )
                    ),
                    "raw_finger_action": cpu(
                        env.action_manager.get_term("hand").raw_actions
                    ),
                    "finger_object_load_N": cpu(_object_contact_by_finger(env)),
                    "action_joint_targets": cpu(
                        env.action_manager.get_term("hand").processed_actions
                    ),
                    "policy_observation": cpu(observation["policy"]),
                    "reference_q": cpu(g["q"]),
                    "reference_wrist_q": cpu(cmd.wrist_reference),
                    "reference_object_xyz_wxyz": cpu(
                        torch.cat(
                            (cmd.object_reference_pos, cmd.object_reference_quat), -1
                        )
                    ),
                    "tip_goal_wrist_m": cpu(g["tips"]),
                    "object_goal_wrist_xyz_xyzw": cpu(g["object_target"]),
                    "object_force_world_N": cpu(_contact(env)),
                    "joint_mask": cpu(g["joint_mask"]),
                    "tip_mask": cpu(g["tip_mask"]),
                    "pattern_ids": cpu(g["pattern_ids"]),
                    "target_timestamp_s": cpu(g["target_timestamp_s"]),
                    "penetration_penalty": cpu(penetration_penalty(env)),
                }
                # Isaac Lab stores weighted terms before multiplication by control dt.
                # Record their contributions without calling stateful reward functions twice.
                terms = env.reward_manager._step_reward
                frame["reward_terms"] = cpu(
                    terms * env.step_dt
                    if step_return is not None
                    else torch.zeros_like(terms)
                )
                frame["reward_total"] = cpu(
                    step_return
                    if step_return is not None
                    else torch.zeros_like(terms[:, 0])
                )
                if a.compact_record:
                    for name in [
                        "policy_observation",
                        "tip_goal_wrist_m",
                        "object_goal_wrist_xyz_xyzw",
                        "joint_mask",
                        "tip_mask",
                        "pattern_ids",
                        "target_timestamp_s",
                    ]:
                        frame.pop(name, None)
                if stage.get("wrist_residual"):
                    frame["action_wrist_residual"] = cpu(
                        env.action_manager.get_term("wrist_residual").raw_actions
                    )
                return frame

            if a.record:
                records.append(capture(obs))
                initial_object = records[0]["actual_object_xyz_wxyz"].copy()
                initial_palm = records[0]["actual_palm_xyz_wxyz"].copy()
                initial_q = records[0]["actual_q"].copy()
                initial_contact = (
                    np.linalg.norm(records[0]["object_force_world_N"], axis=-1) > 0.5
                ).sum(-1) >= 2
            initial_z = env.scene["object"].data.root_pos_w[:, 2].clone()
            streak = torch.zeros_like(counts)
            longest = torch.zeros_like(counts)
            horizon = int(cmd.valid_steps.max()) - 1
            for tick in range(horizon):
                if tick % 35 == 0:
                    print(f"[Evaluation] {pattern} frame {tick}/{horizon}", flush=True)
                if a.push_force_N:
                    forces = torch.zeros((env.num_envs, 1, 3), device=env.device)
                    if (
                        a.push_time_s
                        <= tick * env.step_dt
                        < a.push_time_s + a.push_duration_s
                    ):
                        forces[:, 0, 0] = a.push_force_N * cmd.object_present
                    env.scene["object"].set_external_force_and_torque(
                        forces, torch.zeros_like(forces), is_global=True
                    )
                old_actions = env.action_manager.action.clone()
                if a.reference_replay:
                    term = env.action_manager.get_term("hand")
                    action = ((goals(env)["q"] - term._offset) / term._scale).clamp(
                        -1, 1
                    )
                else:
                    action = policy(obs)
                obs, step_return, done, _ = wrapped.step(action)
                if done.any():
                    raise RuntimeError("Unexpected auto reset during evaluation")
                g = env._v1_action_goal
                robot = cmd.robot
                q = robot.data.joint_pos[:, cmd.hand_ids]
                tips = env.v1_fk(q)
                jm, tm = g["joint_mask"], g["tip_mask"]
                pose, _ = _object_state(env)
                forces = _contact(env)
                error = q - g["q"]
                jmae = (error.abs() * jm).sum(-1) / jm.sum(-1).clamp_min(1)
                jmse = (error.square() * jm).sum(-1) / jm.sum(-1).clamp_min(1)
                terr = ((tips - g["tips"]).norm(dim=-1) * tm).sum(-1) / tm.sum(
                    -1
                ).clamp_min(1)
                pos = (pose[:, :3] - g["object_target"][:, :3]).norm(dim=-1)
                angle = object_angle(env, g)
                contact = (forces.norm(dim=-1) > 0.5).sum(-1) >= 2
                success = (pos < 0.03) & (angle < 0.2) & g["object_valid"]
                rate = (env.action_manager.action - old_actions).square().mean(-1)
                limits = robot.data.soft_joint_pos_limits[:, cmd.hand_ids]
                violations = (
                    ((q < limits[:, :, 0]) | (q > limits[:, :, 1])).float().mean(-1)
                )
                force_norm = forces.norm(dim=-1)
                excessive = (force_norm > 20).float().mean(-1)
                all_force_norm = torch.stack(
                    [
                        env.scene["actor_tactile_" + f].data.net_forces_w[:, 0]
                        for f in ("thumb", "index", "middle", "ring", "pinky")
                    ],
                    1,
                ).norm(dim=-1)
                world_dot = (
                    (env.scene["object"].data.root_quat_w * cmd.object_reference_quat)
                    .sum(-1)
                    .abs()
                    .clamp(0, 1)
                )
                # Contact-loss plus large goal error is an observed drop proxy, not geometry feasibility.
                drop = (
                    env.v1_had_contact & ~contact & (pos > 0.1) & g["object_valid"]
                ).float()
                values = torch.stack(
                    (
                        jmae,
                        jmse,
                        terr,
                        pos,
                        angle,
                        contact.float(),
                        success.float(),
                        rate,
                        violations,
                        drop,
                        (
                            env.scene["object"].data.root_pos_w
                            - env.scene.env_origins
                            - cmd.object_reference_pos
                        ).norm(dim=-1),
                        excessive,
                        force_norm.mean(-1),
                        (all_force_norm > 20).float().mean(-1),
                        2 * torch.acos(world_dot),
                    ),
                    -1,
                )
                active = tick < cmd.valid_steps[cmd.env_episode] - 1
                if stage["stage"] >= 2:
                    lifted = (
                        env.scene["object"].data.root_pos_w[:, 2] - initial_z >= 0.03
                    )
                    grasp = (_object_contact_by_finger(env) > 0.5).sum(-1) >= 2
                    streak = torch.where(active & lifted & grasp, streak + 1, 0)
                    longest = torch.maximum(longest, streak)
                assert torch.isfinite(values[active]).all()
                peaks = torch.stack(
                    (force_norm.max(-1).values, all_force_norm.max(-1).values), -1
                )
                if not torch.isfinite(peaks[active]).all():
                    raise RuntimeError("Nonfinite fingertip contact force")
                force_peaks = torch.maximum(
                    force_peaks, torch.where(active[:, None], peaks, 0.0)
                )
                accum += values * active[:, None]
                counts += active
                if a.record:
                    records.append(capture(obs, step_return))
            values = (accum / counts.clamp_min(1)[:, None]).cpu().numpy()
            for i, path in enumerate(keys):
                if pattern_id >= 5 and not available[i]:
                    continue
                descriptor = json.loads(Path(path).read_text())
                labels = [
                    "joint_mae_rad",
                    "joint_mse_rad",
                    "tip_error_m",
                    "object_position_error_m",
                    "object_angle_rad",
                    "contact_duration_fraction",
                    "pose_success_fraction",
                    "action_rate_mse",
                    "joint_limit_violation_fraction",
                    "drop_proxy_fraction",
                    "reference_object_error_world_m",
                    "object_force_excess_fraction",
                    "mean_tip_object_force_N",
                    "all_contact_force_excess_fraction",
                    "reference_object_angle_world_rad",
                ]
                row = dict(
                    control_source="reference_replay"
                    if a.reference_replay
                    else "policy",
                    reference=path,
                    key=descriptor["key"],
                    kind=descriptor["kind"],
                    pattern="unseen_mask" if a.unseen_mask else pattern,
                    task=stage.get("task_mode", "trajectory"),
                    frames=int(counts[i]),
                    **dict(zip(labels, map(float, values[i]))),
                )
                row["max_lift_grasp_s"] = (
                    float(longest[i]) * env.step_dt
                    if env.v1_object_goal_valid[i]
                    else None
                )
                row["lift_hold_05s"] = (
                    row["max_lift_grasp_s"] >= 0.5
                    if row["max_lift_grasp_s"] is not None
                    else None
                )
                row["actual_object_mass_kg"] = actual_masses_kg[i]
                row["spatial_translation_m"] = cmd.spatial_translation[i].cpu().tolist()
                row["spatial_yaw_rad"] = float(cmd.spatial_yaw[i])
                row["joint_rmse_rad"] = row.pop("joint_mse_rad") ** 0.5
                row["peak_tip_object_force_N"] = float(force_peaks[i, 0])
                row["peak_tip_all_contact_force_N"] = float(force_peaks[i, 1])
                if not goals(env)["joint_mask"][i].any():
                    row["joint_mae_rad"] = None
                    row["joint_rmse_rad"] = None
                if not goals(env)["tip_mask"][i].any():
                    row["tip_error_m"] = None
                if not env.v1_object_goal_valid[i]:
                    for label in [
                        "object_position_error_m",
                        "object_angle_rad",
                        "pose_success_fraction",
                        "drop_proxy_fraction",
                        "reference_object_error_world_m",
                        "reference_object_angle_world_rad",
                        "object_force_excess_fraction",
                        "mean_tip_object_force_N",
                        "peak_tip_object_force_N",
                        "contact_duration_fraction",
                    ]:
                        row[label] = None
                rows.append(row)
                if a.record:
                    folder = a.output / "recordings" / f"{pattern}_{i:04}"
                    folder.mkdir(parents=True, exist_ok=True)
                    n = int(counts[i]) + 1
                    arrays = {
                        key: np.stack([frame[key][i] for frame in records[:n]])
                        for key in records[0]
                    }
                    arrays["time_s"] = np.arange(n) * env.step_dt
                    arrays.update(
                        reward_names=np.asarray(env.reward_manager.active_terms),
                        initial_object_xyz_wxyz=initial_object[i],
                        initial_palm_xyz_wxyz=initial_palm[i],
                        initial_q=initial_q[i],
                        initial_two_tip_contact=initial_contact[i],
                    )
                    np.savez_compressed(folder / "trajectory.npz", **arrays)
                    (folder / "report.json").write_text(
                        json.dumps(
                            {
                                "sample_id": folder.name,
                                "kind": descriptor["kind"],
                                "selection": "reference replay diagnostic"
                                if a.reference_replay
                                else "v1 evaluation",
                                "sequence_key": descriptor["key"],
                                "object_asset": descriptor.get(
                                    "object_usd", descriptor.get("object_urdf")
                                ),
                                "descriptor": descriptor,
                                "joint_names": settings["joint_names"],
                                "recording_metrics": row,
                                "pattern": pattern,
                                "checkpoint": str(a.checkpoint),
                                "reference": path,
                            },
                            indent=2,
                        )
                        + "\n"
                    )
            print("Completed", pattern, flush=True)
            if a.unseen_mask:
                break
    (a.output / "per_reference.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (a.output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    held = [r["lift_hold_05s"] for r in rows if r["lift_hold_05s"] is not None]
    (a.output / "summary.json").write_text(
        json.dumps(
            {
                "lift_hold_05s": {"successes": sum(held), "episodes": len(held)},
                "control_source": "reference_replay"
                if a.reference_replay
                else "policy",
                "checkpoint": str(a.checkpoint),
                "rows": len(rows),
                "actor_oracle_object_state": stage["stage"] >= 2,
                "diagnostics": {
                    "small_gpu_scene": a.small_gpu_scene,
                    "simulator_device": str(env.device),
                    "policy_device": str(policy_device),
                    "evaluation_seed": a.evaluation_seed,
                    "training_spatial_augmentation_disabled": a.no_training_spatial_augmentation,
                    "compact_record": a.compact_record,
                    "current_frame_only": a.current_frame_only,
                    "freeze_latent": a.freeze_latent,
                    "initial_object_xy_m": a.initial_object_xy_m,
                    "initial_object_yaw_rad": a.initial_object_yaw_rad,
                    "friction_scale": a.friction_scale,
                    "push_force_N": a.push_force_N,
                    "push_time_s": a.push_time_s,
                    "push_duration_s": a.push_duration_s,
                },
                "scope": "Explicit supplied references; no held-out claim unless using the V1 val/test split",
                "physics_feasibility": "Not certified by pose success; inspect contact/limit/drop proxies and recorded trajectories",
            },
            indent=2,
        )
        + "\n"
    )
    wrapped.close()
except BaseException:
    import sys
    import traceback

    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    raise
finally:
    app.app.close()
