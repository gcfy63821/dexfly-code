# pyright: reportGeneralTypeIssues=false
# ruff: noqa: E402, E501
"""Train structured goal-conditioned 22-action teacher using the existing PPO pipeline."""

import argparse
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher
from dexfly_training.checkpoint_io import teacher_settings, upgrade_teacher_metadata

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--config", type=Path, default=(Path(__file__).parent / "configs" / "teacher.yaml"))
p.add_argument("--sequences", type=Path, required=True)
p.add_argument(
    "--settings",
    type=Path,
    default=(Path(__file__).parent / "configs" / "robot.json"),
    help="Robot/action JSON; checkpoint weights are not used",
)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--resume", type=Path)
p.add_argument(
    "--warmstart-no-wrist-xyz",
    type=Path,
    help="Remove absolute wrist XYZ and use measured-palm reference deltas; restart optimizers",
)
p.add_argument(
    "--warmstart-no-wrist-xy",
    type=Path,
    help="Convert a full-observation teacher checkpoint, omit wrist XY from actor/critic; restart optimizers",
)
p.add_argument("--num-envs", type=int, default=8192)
p.add_argument(
    "--iterations", type=int, default=5000,
    help="Updates in this invocation, added to any resumed progress (default: 5000)",
)
p.add_argument("--seed", type=int, default=42)
p.add_argument(
    "--scene-seed",
    type=int,
    help="Fixed scene-bank selection seed; change between resumed training rounds to cover a larger pool",
)
p.add_argument(
    "--scene-allocation",
    type=Path,
    help="Explicit descriptor path per environment slot; repetitions set sampling weight",
)
p.add_argument("--grasp-library", type=Path)
p.add_argument(
    "--smoke",
    action="store_true",
    help="Small implementation check; allows Stage3 reference initialization without a measured grasp library",
)
p.add_argument(
    "--sharpadex-full-pool",
    type=Path,
    help="Packed full-train SharpaDex free-hand windows; resample free-hand scenes at reset",
)
p.add_argument(
    "--unbounded-teacher-std",
    action="store_true",
    help="Reproduce the original run with unconstrained learned action noise.",
)
p.add_argument(
    "--current-contacts-only",
    action="store_true",
    help="Read current contact forces on demand without unused substep history.",
)
AppLauncher.add_app_launcher_args(p)
p.set_defaults(headless=True)
a = p.parse_args()
if sum(bool(x) for x in (a.resume, a.warmstart_no_wrist_xy, a.warmstart_no_wrist_xyz)) > 1:
    p.error("Choose one resume/warmstart checkpoint")
a.warmstart_checkpoint = a.warmstart_no_wrist_xyz or a.warmstart_no_wrist_xy
world_size = int(os.environ.get("WORLD_SIZE", "1"))
rank = int(os.environ.get("RANK", "0"))
local_rank = int(os.environ.get("LOCAL_RANK", "0"))
base_seed = a.seed
if world_size > 1:
    a.device = f"cuda:{local_rank}"
    a.distributed = True
    a.seed = base_seed + rank
    # Each rank owns its simulator and files; only rank zero writes model checkpoints.
    if rank:
        a.output = a.output / f"rank{rank}"
import yaml

stage = yaml.safe_load(a.config.read_text())
if a.unbounded_teacher_std:
    stage.pop("action_std_range", None)
    stage["ppo"].pop("min_learning_rate", None)
if a.current_contacts_only:
    stage["current_contacts_only"] = True
if world_size > 1 and not stage.get("tracking"):
    p.error("Multi-rank entry currently supports this teacher recipe only")
if a.warmstart_no_wrist_xyz and not stage.get("tracking", {}).get("no_wrist_xyz"):
    p.error("XYZ warmstart requires tracking.no_wrist_xyz")
if a.warmstart_no_wrist_xy and not stage.get("tracking", {}).get("no_wrist_xy"):
    p.error("No-XY warmstart requires tracking.no_wrist_xy")
if a.resume and stage.get("tracking"):
    previous_tracking = teacher_settings(a.resume)[
        "stage"
    ].get("tracking", {})
    for key, value in stage["tracking"].items():
        if previous_tracking.get(key) != value:
            raise ValueError(f"Teacher resume configuration differs: {key}")
if a.grasp_library:
    stage["grasp_library"] = str(a.grasp_library.resolve())
if stage["stage"] == 3 and not stage.get("grasp_library") and not a.smoke:
    p.error("Formal Stage3 requires a measured --grasp-library from Stage2 evaluation")
from dexfly_training.hoi.data.reference_dataset import read_manifest
from dexfly_training.hoi.control.data import allocate_fixed_scenes

keys = read_manifest(a.sequences)
scene_seed = base_seed if a.scene_seed is None else a.scene_seed
if a.scene_allocation:
    global_allocated = json.loads(a.scene_allocation.read_text())
    known_scenes = set(keys)
    if (
        not isinstance(global_allocated, list)
        or len(global_allocated) != a.num_envs * world_size
        or not all(isinstance(path, str) and path in known_scenes for path in global_allocated)
    ):
        p.error(
            "Scene allocation must contain exactly one known descriptor path per environment slot"
        )
else:
    global_allocated = allocate_fixed_scenes(keys, a.num_envs * world_size, scene_seed)
allocated = global_allocated[rank::world_size]
if (a.output / "params").exists() or (world_size == 1 and a.output.exists()):
    p.error("Output directory already exists; select a new output path")
a.output.mkdir(parents=True, exist_ok=world_size > 1)
params = a.output / "params"
params.mkdir()
(params / "sequences.json").write_text(json.dumps(allocated, indent=2) + "\n")
os.environ["SHARPA_MIXED_REFERENCE_FILE"] = str((params / "sequences.json").resolve())
os.environ["SHARPA_SEQUENCE_FILE"] = os.environ["SHARPA_MIXED_REFERENCE_FILE"]
os.environ.setdefault("SHARPA_DATA_ROOT", str(Path(__file__).resolve().parents[2] / "data"))
os.environ["SHARPA_WRIST_RANDOM"] = "0"
app = AppLauncher(a)
code = 0
try:
    if stage.get("local_asset_fastpath", False):
        # Isaac Lab's remote availability coroutine sleeps for each local USD
        # too. Thousands of fixed scenes otherwise spend minutes in this probe.
        # USD loading still validates contents/references; remote paths retain
        # the original availability check. This only changes this process.
        from isaaclab.sim.spawners.from_files import from_files as usd_spawner

        original_usd_check = usd_spawner.check_usd_path_with_timeout

        def check_local_or_remote_usd(usd_path, *args, **kwargs):
            return (
                True if os.path.isfile(usd_path) else original_usd_check(usd_path, *args, **kwargs)
            )

        usd_spawner.check_usd_path_with_timeout = check_local_or_remote_usd
        print("[Assets] local USD existence fast path enabled; remote check unchanged", flush=True)
    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import parse_env_cfg

    import dexfly_training.hoi.tasks  # noqa: F401
    from dexfly_training.hoi.control.environment import configure_v1, goals
    from dexfly_training.hoi.control.policy import V1OnPolicyRunner
    from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.agents.rsl_rl_ppo_cfg import (
        HandLocalPPORunnerCfg,
    )
    from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.contact_teacher import (
        configure_contact_teacher,
    )
    from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.hand_local_env_cfg import (
        verify_object_assignment,
    )

    torch.set_num_threads(1)
    if a.resume and stage.get("initialization_curriculum_steps", 0):
        from dexfly_training.hoi.control.data import resumed_curriculum_steps

        previous = teacher_settings(a.resume)
        restored_iteration = torch.load(a.resume, map_location="cpu", weights_only=False)["iter"]
        rollout_steps = previous["stage"].get("ppo", {}).get("num_steps_per_env", 32)
        stage["initialization_curriculum_offset_steps"] = (
            (restored_iteration + 1) * rollout_steps
            if stage.get("tracking")
            else resumed_curriculum_steps(previous, restored_iteration, rollout_steps)
        )
    if a.resume and stage.get("spatial_augmentation", {}).get("curriculum_ramp_steps"):
        previous = teacher_settings(a.resume)
        restored_iteration = torch.load(a.resume, map_location="cpu", weights_only=False)["iter"]
        steps = previous["stage"].get("ppo", {}).get("num_steps_per_env", 32)
        start_iteration = previous.get("spatial_curriculum_start_iteration")
        if start_iteration is None:
            start_iteration = (
                restored_iteration + 1 if not previous["stage"].get("spatial_augmentation") else 0
            )
        stage["spatial_augmentation"]["curriculum_offset_steps"] = (
            max(0, restored_iteration + 1 - start_iteration) * steps
        )
    wrist_curriculum = stage.get("wrist_offset", {})
    wrist_start_iteration = 0
    if wrist_curriculum and a.resume:
        previous = teacher_settings(a.resume)
        restored_iteration = torch.load(a.resume, map_location="cpu", weights_only=False)["iter"]
        wrist_start_iteration = previous.get("wrist_offset_start_iteration", restored_iteration + 1)
        wrist_curriculum["curriculum_offset_steps"] = max(
            0, restored_iteration + 1 - wrist_start_iteration
        ) * stage.get("ppo", {}).get("num_steps_per_env", 32)
    force_curriculum = stage.get("object_force_curriculum", {})
    if force_curriculum.get("curriculum_ramp_steps") and a.resume:
        previous = teacher_settings(a.resume)
        restored_iteration = torch.load(a.resume, map_location="cpu", weights_only=False)["iter"]
        steps = previous["stage"].get("ppo", {}).get("num_steps_per_env", 32)
        start_iteration = previous.get("object_force_curriculum_start_iteration")
        if start_iteration is None:
            start_iteration = restored_iteration + 1
        force_curriculum["curriculum_offset_steps"] = (
            max(0, restored_iteration + 1 - start_iteration) * steps
        )
    object_curriculum = stage.get("object_reset_noise_curriculum", {})
    if object_curriculum.get("ramp_steps"):
        object_curriculum.setdefault("offset_steps", 0)
        if a.resume:
            previous = teacher_settings(a.resume)
            previous_curriculum = previous["stage"].get("object_reset_noise_curriculum", {})
            if previous_curriculum.get("ramp_steps"):
                restored_iteration = torch.load(a.resume, map_location="cpu", weights_only=False)[
                    "iter"
                ]
                start_iteration = previous.get("object_reset_noise_curriculum_start_iteration")
                if start_iteration is None:
                    origin = Path(previous.get("initialization", ""))
                    if origin.is_file():
                        start_iteration = (
                            int(torch.load(origin, map_location="cpu", weights_only=False)["iter"])
                            + 1
                        )
                    else:
                        start_iteration = restored_iteration + 1
                steps = previous["stage"].get("ppo", {}).get("num_steps_per_env", 32)
                object_curriculum["offset_steps"] = (
                    max(0, restored_iteration + 1 - start_iteration) * steps
                )
    settings = json.loads(a.settings.read_text())
    if not Path(settings["robot_usd"]).is_absolute():
        settings["robot_usd"] = str(
            (Path(__file__).resolve().parents[2] / settings["robot_usd"]).resolve()
        )
    settings.update(
        reference_training_mode="trajectory", achieved_targets=None, contact_targets=None
    )
    cfg = parse_env_cfg("Sharpa-Hand-Local-v0", device=a.device, num_envs=a.num_envs)
    cfg.seed = a.seed
    configure_contact_teacher(cfg, None, settings["robot_usd"], settings, physical_reset=True)
    if a.sharpadex_full_pool:
        import numpy as np

        with np.load(a.sharpadex_full_pool / "segments.npz") as segments:
            starts = segments["start"]
            stops = segments["stop"]
        source_time = np.load(a.sharpadex_full_pool / "time.npy", mmap_mode="r")
        longest = float((source_time[stops - 1] - source_time[starts]).max())
        cfg.episode_length_s = max(
            cfg.episode_length_s, longest + 2 * float(cfg.decimation * cfg.sim.dt)
        )
        print(
            f"[SharpaDexFullPool] timeout {cfg.episode_length_s:.3f}s covers longest {longest:.3f}s segment",
            flush=True,
        )
        cfg.commands.reference.sharpadex_full_pool = str(a.sharpadex_full_pool.resolve())
        cfg.commands.reference.sharpadex_full_pool_seed = a.seed
        cfg.commands.reference.sharpadex_full_pool_coverage = str(
            a.output / "sharpadex_coverage.json"
        )
    tracking = stage.get("tracking")
    if tracking:
        from dexfly_training.hoi.control.tracking_environment import configure_tracking
        from dexfly_training.hoi.control.tracking_policy import TrackingOnPolicyRunner

        actor_width, critic_width = configure_tracking(cfg, stage, a.output / "patterns")
    else:
        actor_width, critic_width = configure_v1(cfg, stage, a.output / "patterns")
    from isaaclab.managers import RewardTermCfg

    (params / "reward_terms.json").write_text(
        json.dumps(
            {
                name: dict(weight=term.weight, function=term.func.__name__)
                for name, term in vars(cfg.rewards).items()
                if isinstance(term, RewardTermCfg)
            },
            indent=2,
        )
        + "\n"
    )
    from dexfly_training.hoi.control.auxiliary_objects import (
        configure_auxiliary_objects,
    )

    configure_auxiliary_objects(cfg)
    if stage.get("current_contacts_only"):
        from .contact_sampling import current_contacts_only

        changed = current_contacts_only(cfg.scene)
        print(f"[Contacts] Current forces only for {len(changed)} sensors", flush=True)
        (params / "contact_sampling.json").write_text(json.dumps(changed, indent=2))
    env = gym.make("Sharpa-Hand-Local-v0", cfg=cfg).unwrapped
    errors = verify_object_assignment(env)
    if errors:
        raise ValueError(errors)
    env.reset()
    cmd = env.command_manager.get_term("reference")
    if stage.get("table_grasp_start_at_zero"):
        entry = cmd.table_grasp_approach[cmd.env_episode]
        assert (cmd.time_step[entry] == 0).all()
        if entry.any():
            q = cmd.robot.data.joint_pos[entry][:, cmd.hand_ids]
            torch.testing.assert_close(
                q, cmd.ref_hand[cmd.env_episode[entry], 0], atol=1e-4, rtol=0
            )
        (a.output / "approach_reset.json").write_text(
            json.dumps(
                dict(
                    approach_environments=int(entry.sum()),
                    total_environments=env.num_envs,
                    start_frames=cmd.time_step[entry].unique().tolist(),
                )
            )
        )

    if stage.get("button_teacher"):
        editor = getattr(env, "button_training_editor", None)
        if editor is None:
            raise RuntimeError("Button teacher editor was not installed")
        counts = torch.bincount(editor.mode, minlength=4).cpu().tolist()
        button_summary = dict(
            initial_mode_counts=counts,
            editable_slots=int((editor.close_by_episode[cmd.env_episode] > 0).sum()),
            envs=env.num_envs,
        )
        (a.output / "button_schedule_initial.json").write_text(
            json.dumps(button_summary, indent=2) + "\n"
        )
        print("[ButtonSchedule]", button_summary, flush=True)
    if stage.get("object_pose_dr"):
        pose_dr = stage["object_pose_dr"]
        bias_pos = env._tracking_pose_bias_pos
        bias_rot = env._tracking_pose_bias_rot
        if pose_dr.get("bias_pos_m", 0) > 0 and not bool(bias_pos.abs().max() > 0):
            raise ValueError(
                "Object pose DR position bias was not written into the observation buffer"
            )
        if pose_dr.get("bias_rot_rad", 0) > 0 and not bool(bias_rot.abs().max() > 0):
            raise ValueError(
                "Object pose DR rotation bias was not written into the observation buffer"
            )
        dr_check = dict(
            control_dr=stage.get("control_dr"),
            profile=stage.get("control_dr_profile"),
            position_bias_abs_max_m=float(bias_pos.abs().max()),
            rotation_bias_abs_max_rad=float(bias_rot.abs().max()),
            action_delay_max_steps=stage.get("action_delay_max_steps", 0),
            real_hand_joint_limits=stage.get("real_hand_joint_limits", False),
        )
        (a.output / "dr_validation.json").write_text(json.dumps(dr_check, indent=2) + "\n")
        print("[DRValidation]", dr_check, flush=True)
    if stage.get("open_hand_reset_probability", 0.0):
        selected = cmd.open_hand_reset
        if selected.any():
            bounds = cmd.robot.data.soft_joint_pos_limits[:, cmd.hand_ids]
            expected = torch.zeros_like(cmd.robot.data.joint_pos[:, cmd.hand_ids]).clamp(
                bounds[..., 0], bounds[..., 1]
            )
            if stage.get("real_hand_joint_limits", False):
                expected = expected.clamp(
                    env.v1_real_hand_bounds[:, 0], env.v1_real_hand_bounds[:, 1]
                )
            if not bool(
                (
                    cmd.object_present[selected]
                    & (cmd.target_lift[cmd.env_episode[selected]] >= 0.02)
                ).all()
            ):
                raise ValueError("Open-hand reset selected a non-lift HOI environment")
            torch.testing.assert_close(
                cmd.robot.data.joint_pos[selected][:, cmd.hand_ids],
                expected[selected],
                atol=1e-5,
                rtol=1e-5,
            )
            if not bool(
                (cmd.time_step[selected] == 0).all()
                and (
                    cmd.open_hand_pause_remaining[selected] == stage["open_hand_reset_pause_steps"]
                ).all()
            ):
                raise ValueError(
                    "Open-hand reset did not start at frame zero with the configured wrist pause"
                )
        summary = {
            "selected": int(selected.sum()),
            "eligible": int(
                (cmd.object_present & (cmd.target_lift[cmd.env_episode] >= 0.02)).sum()
            ),
            "pause_steps": int(stage["open_hand_reset_pause_steps"]),
        }
        (a.output / "open_hand_reset_validation.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print("[OpenHandReset]", summary, flush=True)
    if stage.get("object_reset_position_noise_m", 0.0) or stage.get(
        "object_reset_yaw_noise_rad", 0.0
    ):
        from dexfly_training.hoi.control.geometry import rotation_error

        present = cmd.object_present.bool()
        actual = env.scene["object"].data
        offset = (actual.root_pos_w - env.scene.env_origins - cmd.object_reference_pos).norm(
            dim=-1
        )[present]
        yaw = rotation_error(
            actual.root_quat_w[:, [1, 2, 3, 0]], cmd.object_reference_quat[:, [1, 2, 3, 0]]
        )[present]
        reset_summary = dict(
            hoi_envs=int(present.sum()),
            position_offset_mean_m=float(offset.mean()) if offset.numel() else 0.0,
            position_offset_max_m=float(offset.max()) if offset.numel() else 0.0,
            orientation_offset_mean_rad=float(yaw.mean()) if yaw.numel() else 0.0,
            orientation_offset_max_rad=float(yaw.max()) if yaw.numel() else 0.0,
            reset_selected=int(cmd.object_reset_active[present].sum()),
            position_perturbed=int((offset > 1e-6).sum()),
            orientation_perturbed=int((yaw > 1e-6).sum()),
            position_orientation_disagree=int(((offset > 1e-6) != (yaw > 1e-6)).sum()),
        )
        (a.output / "object_reset_perturbation.json").write_text(
            json.dumps(reset_summary, indent=2) + "\n"
        )
        print("[ObjectResetPerturbation]", reset_summary, flush=True)
    if stage.get("dexcanvas_mass_dr_kg") is not None:
        kinds = torch.tensor(
            [json.loads(Path(p).read_text())["kind"] == "dexcanvas" for p in cmd.cfg.sequences],
            device="cpu",
        )
        selected = kinds[cmd.env_episode.cpu()]
        masses = env.scene["object"].root_physx_view.get_masses().sum(-1).cpu()[selected]
        print(
            "[DexCanvasMass] actual PhysX kg: count=",
            len(masses),
            "min/mean/max=",
            [float(masses.min()), float(masses.mean()), float(masses.max())] if len(masses) else [],
            flush=True,
        )
    if stage.get("object_mass_dr_kg") is not None:
        from collections import defaultdict

        by_source = defaultdict(list)
        physical_masses = env.scene["object"].root_physx_view.get_masses().sum(-1).cpu()
        for env_index, episode_id in enumerate(cmd.env_episode.cpu().tolist()):
            d = json.loads(Path(cmd.cfg.sequences[episode_id]).read_text())
            if bool(cmd.object_present[env_index]):
                by_source[d.get("source_dataset", d["kind"])].append(
                    float(physical_masses[env_index])
                )
        mass_summary = {
            source: dict(
                count=len(values),
                min_kg=min(values),
                mean_kg=sum(values) / len(values),
                max_kg=max(values),
            )
            for source, values in by_source.items()
        }
        (a.output / "object_mass_dr_validation.json").write_text(
            json.dumps(mass_summary, indent=2) + "\n"
        )
        print("[ObjectMassDR]", mass_summary, flush=True)
    env.scene["robot"].write_joint_limits_to_sim(
        torch.tensor([[[-314.159, 314.159]] * 3], device=env.device)
        .expand(env.num_envs, -1, -1)
        .contiguous(),
        joint_ids=cmd.wrist_ids[3:],
    )
    if (
        any(cfg.commands.reference.spatial_translation_m) or cfg.commands.reference.spatial_yaw_rad
    ) and not cfg.commands.reference.spatial_curriculum_ramp_steps:
        initial_transform = cmd.spatial_translation.clone()
        env.reset()
        assert not torch.equal(initial_transform, cmd.spatial_translation), (
            "Spatial transforms did not resample"
        )
        torch.testing.assert_close(
            env.scene["object"].data.root_pos_w - env.scene.env_origins,
            cmd.object_reference_pos,
            atol=1e-5,
            rtol=1e-5,
        )
        print(
            "[OnlineSpatial] reset resampling and object/reference alignment verified; translation range:",
            cmd.spatial_translation.amin(0).tolist(),
            cmd.spatial_translation.amax(0).tolist(),
            "yaw range:",
            float(cmd.spatial_yaw.min()),
            float(cmd.spatial_yaw.max()),
            flush=True,
        )
    observations = env.observation_manager.compute()
    if stage.get("real_hand_joint_limits", False):
        real_limits = env.v1_real_hand_bounds
        actual_limits = cmd.robot.root_physx_view.get_dof_limits()[:, cmd.hand_ids].to(env.device)
        torch.testing.assert_close(
            actual_limits, real_limits[None].expand(env.num_envs, -1, -1), atol=1e-5, rtol=1e-5
        )
        (a.output / "real_hand_limits.json").write_text(
            json.dumps(
                {
                    "limits_rad": real_limits.cpu().tolist(),
                    "physical_limits_verified": True,
                    "normalization": "source checkpoint bounds retained",
                    "reset": "clamp to real limits",
                    "action": "clip after EMA",
                },
                indent=2,
            )
            + "\n"
        )
        print(
            "[RealHandLimits] physical joint limits verified; checkpoint normalization retained",
            flush=True,
        )
    if stage.get("full_reference_observation"):
        full_goal = goals(env)
        assert full_goal["joint_mask"].all() and full_goal["tip_mask"].all()
    action_dim = 28 if stage.get("wrist_residual", False) else 22
    assert env.action_manager.total_action_dim == action_dim
    assert (
        observations["policy"].shape[-1] == actor_width
        and observations["critic"].shape[-1] == critic_width
    )
    agent = HandLocalPPORunnerCfg()
    agent.seed = a.seed
    agent.max_iterations = a.iterations
    agent.device = a.device
    agent.save_interval = int(stage.get("save_interval", 100))
    agent.obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    ppo = dict(stage.get("ppo", {}))
    agent.policy.init_noise_std = ppo.get("init_noise_std", 0.03)
    agent.num_steps_per_env = ppo.get("num_steps_per_env", 32)
    mini_batch_size = ppo.pop("mini_batch_size", None)
    if mini_batch_size is not None:
        samples = a.num_envs * agent.num_steps_per_env
        if (
            not isinstance(mini_batch_size, int)
            or mini_batch_size <= 0
            or samples % mini_batch_size
        ):
            raise ValueError(
                "mini_batch_size must be a positive integer dividing num_envs * num_steps_per_env"
            )
        if "num_mini_batches" in ppo:
            raise ValueError("Specify mini_batch_size or num_mini_batches, not both")
        ppo["num_mini_batches"] = samples // mini_batch_size
    config = agent.to_dict()
    config["algorithm"]["class_name"] = "PPO"
    config["empirical_normalization"] = False
    if stage.get("checkpoint_joint_order_sidecar", False):
        config["checkpoint_joint_order_sidecar"] = True
    config["policy"]["release_normalization"] = stage.get("release_normalization", False)
    if stage.get("bounds_loss_coef") is not None:
        config["algorithm"]["bounds_loss_coef"] = stage["bounds_loss_coef"]
    for key, value in ppo.items():
        if key in ("init_noise_std", "num_steps_per_env"):
            continue
        if key == "min_learning_rate" and tracking:
            config["algorithm"][key] = value
            continue
        if key not in config["algorithm"]:
            raise ValueError(f"Unknown PPO setting: {key}")
        config["algorithm"][key] = value
    config["policy"]["actor_obs_normalization"] = False
    config["policy"]["critic_obs_normalization"] = False
    if stage.get("button_teacher"):
        config["algorithm"]["freeze_actor_updates"] = int(
            stage.get("button_freeze_actor_updates", 0)
        )
    if tracking:
        tracking = dict(tracking, history_length=stage.get("history_length", 8))
        if a.resume:
            tracking = teacher_settings(a.resume)["stage"][
                "tracking"
            ]
        elif a.warmstart_checkpoint:
            previous_tracking = teacher_settings(a.warmstart_checkpoint)["stage"]["tracking"]
            if previous_tracking.get("no_wrist_xy", False):
                raise ValueError("Warmstart source already omits XY; use resume")
            for key in (
                "bottleneck",
                "latent_dim",
                "future_frames",
                "future_spacing_s",
                "history_length",
            ):
                if tracking.get(key) != previous_tracking.get(key):
                    raise ValueError("No-XY warmstart requires same " + key)
            tracking.update(
                reference_mean=previous_tracking["reference_mean"],
                reference_std=previous_tracking["reference_std"],
            )
        else:
            tracking["reference_mean"] = env.tracking_bank["mean"].cpu().tolist()
            tracking["reference_std"] = env.tracking_bank["std"].cpu().tolist()
        stage["tracking"] = tracking
        config["policy"]["tracking"] = tracking
    metadata = dict(
        settings,
        architecture="hand_hoi_tracking_v1" if tracking else "control_structured",
        stage=stage,
        action_dim=action_dim,
        actor_observation_width=actor_width,
        critic_observation_width=critic_width,
        quaternion_order="xyzw in public goals; wxyz in simulator",
        actor_oracle_object_state=stage["stage"] >= 2,
        deployment_status="privileged-observation simulation teacher; not a real-world student",
        reference_masking="full joint and fingertip reference"
        if stage.get("full_reference_observation")
        else "active goal constraints",
        reward_reference_scope="full" if stage.get("tracking_reward_style") == "dexx" else "masked",
        wrist_residual=stage.get("wrist_residual", False),
        seed=a.seed,
        num_envs=a.num_envs,
        iterations=a.iterations,
        scene_seed=scene_seed,
        world_size=world_size,
        rank=rank,
        total_num_envs=a.num_envs * world_size,
        selected_references=len(set(allocated)),
        candidate_references=len(keys),
        initialization=str(a.resume or a.warmstart_checkpoint)
        if (a.resume or a.warmstart_checkpoint)
        else "fresh PPO",
        source_sequences=str(a.sequences),
        smoke=a.smoke,
        sharpadex_full_pool=str(a.sharpadex_full_pool.resolve()) if a.sharpadex_full_pool else None,
    )
    if a.warmstart_checkpoint:
        spatial_start_iteration = (
            int(torch.load(a.warmstart_checkpoint, map_location="cpu", weights_only=False)["iter"])
            + 1
        )
    elif a.resume:
        previous = teacher_settings(a.resume)
        spatial_start_iteration = previous.get("spatial_curriculum_start_iteration")
        if spatial_start_iteration is None:
            spatial_start_iteration = (
                int(torch.load(a.resume, map_location="cpu", weights_only=False)["iter"]) + 1
                if not previous["stage"].get("spatial_augmentation")
                else 0
            )
    else:
        spatial_start_iteration = 0
    metadata["spatial_curriculum_start_iteration"] = spatial_start_iteration
    if wrist_curriculum:
        metadata["wrist_offset_start_iteration"] = wrist_start_iteration
    if force_curriculum:
        if a.resume:
            previous = teacher_settings(a.resume)
            force_start_iteration = previous.get("object_force_curriculum_start_iteration")
            if force_start_iteration is None:
                force_start_iteration = (
                    int(torch.load(a.resume, map_location="cpu", weights_only=False)["iter"]) + 1
                )
        else:
            force_start_iteration = 0
        metadata["object_force_curriculum_start_iteration"] = force_start_iteration
    if stage.get("object_reset_noise_curriculum", {}).get("ramp_steps"):
        if a.resume:
            previous = teacher_settings(a.resume)
            start_iteration = previous.get("object_reset_noise_curriculum_start_iteration")
            if start_iteration is None:
                previous_curriculum = previous["stage"].get("object_reset_noise_curriculum", {})
                origin = Path(previous.get("initialization", ""))
                if previous_curriculum.get("ramp_steps") and origin.is_file():
                    start_iteration = (
                        int(torch.load(origin, map_location="cpu", weights_only=False)["iter"]) + 1
                    )
                else:
                    start_iteration = (
                        int(torch.load(a.resume, map_location="cpu", weights_only=False)["iter"])
                        + 1
                    )
        else:
            start_iteration = (
                int(
                    torch.load(a.warmstart_checkpoint, map_location="cpu", weights_only=False)[
                        "iter"
                    ]
                )
                + 1
                if a.warmstart_checkpoint
                else 0
            )
        metadata["object_reset_noise_curriculum_start_iteration"] = start_iteration
    (params / "hand_motion.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (params / "agent.yaml").write_text(yaml.safe_dump(config))
    (params / "stage.yaml").write_text(yaml.safe_dump(stage))
    from collections import Counter

    distribution = Counter(
        (
            json.loads(Path(x).read_text())["key"].split("/")[0],
            json.loads(Path(x).read_text()).get("task_family", "unknown"),
        )
        for x in allocated
    )
    (a.output / "sampling_distribution.json").write_text(
        json.dumps(
            [{"source": s, "task": t, "envs": n} for (s, t), n in distribution.items()], indent=2
        )
        + "\n"
    )
    wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
    if force_curriculum:
        from dexfly_training.hoi.control.object_force_curriculum import (
            install_object_force_curriculum,
        )

        install_object_force_curriculum(wrapped, env, cmd, force_curriculum)
        print("[ObjectForce] curriculum configured:", force_curriculum, flush=True)
    runner_class = TrackingOnPolicyRunner if tracking else V1OnPolicyRunner
    if stage.get("sapg"):
        if not tracking or world_size != 1:
            raise ValueError("SAPG currently requires single-GPU Tracking")
        from dexfly_training.hoi.control.tracking_sapg import TrackingSAPGRunner

        config["sapg"] = stage["sapg"]
        (params / "agent.yaml").write_text(yaml.safe_dump(config))
        runner_class = TrackingSAPGRunner
    runner = runner_class(wrapped, config, log_dir=str(a.output), device=a.device)
    if world_size > 1:
        runner.alg.broadcast_parameters()
        if not a.resume:
            tracking["reference_mean"] = runner.alg.policy.actor.reference_mean.cpu().tolist()
            tracking["reference_std"] = runner.alg.policy.actor.reference_std.cpu().tolist()
            (params / "hand_motion.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if a.warmstart_checkpoint:
        from dexfly_training.hoi.control.tracking_observation import (
            no_xy_checkpoint,
        )

        checkpoint = torch.load(a.warmstart_checkpoint, map_location=a.device, weights_only=False)
        upgrade_teacher_metadata(checkpoint)
        converted = no_xy_checkpoint(
            checkpoint,
            runner.alg.policy.state_dict(),
            stage.get("history_length", 8),
            drop_xyz=bool(a.warmstart_no_wrist_xyz),
        )
        converted["tracking_config"] = tracking
        converted_path = params / (
            "warmstart_no_xyz.pt" if a.warmstart_no_wrist_xyz else "warmstart_no_xy.pt"
        )
        torch.save(converted, converted_path)
        runner.load(str(converted_path), load_optimizer=False)
        print(
            "[WristPositionWarmstart] restored converted network/statistics; optimizer restarted; actor/critic widths:",
            actor_width,
            critic_width,
            flush=True,
        )
    if a.resume:
        previous = teacher_settings(a.resume)
        if previous.get("architecture") != metadata["architecture"]:
            raise ValueError("Resume requires the same architecture")
        if previous.get("action_dim", 22) == 22 and action_dim == 28:
            from dexfly_training.hoi.control.warmstart import (
                expand_wrist_checkpoint,
            )

            checkpoint = torch.load(a.resume, map_location=a.device, weights_only=False)
            checkpoint = expand_wrist_checkpoint(checkpoint, runner.alg.policy.state_dict())
            expanded = params / "warmstart_28.pt"
            torch.save(checkpoint, expanded)
            runner.load(str(expanded), load_optimizer=False, map_location=a.device)
            print(
                "Warmstart: finger/critic/normalization restored; new wrist mean zero; optimizer restarted"
            )
        else:
            reset_optimizer = bool(stage.get("reset_optimizer_on_resume", False))
            runner.load(str(a.resume), load_optimizer=not reset_optimizer, map_location=a.device)
            if reset_optimizer:
                print(
                    "[PostTrain] restored policy and normalization; optimizer restarted for changed reward",
                    flush=True,
                )
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
        # Change the starting rate once at the reward transition. Later resumes
        # in the same phase keep the rate adapted by PPO.
        resume_lr = stage.get("resume_learning_rate")
        prior = previous["stage"]
        entering_object_only = (
            stage.get("reward_mode") == "object_only" and prior.get("reward_mode") != "object_only"
        )
        entering_full = (
            a.config.name == "full.yaml" and not prior.get("trajectory_slip", False)
        )
        if resume_lr is None and (entering_object_only or entering_full):
            resume_lr = stage["ppo"]["learning_rate"]
        if resume_lr is not None:
            resume_lr = float(resume_lr)
            if not 0 < resume_lr < float("inf"):
                raise ValueError("resume_learning_rate must be finite and positive")
            for optimizer in (runner.alg.optimizer, getattr(runner.alg, "critic_optimizer", None)):
                if optimizer is not None:
                    for group in optimizer.param_groups:
                        group["lr"] = resume_lr
            runner.alg.learning_rate = resume_lr
            runner.alg.actor_warmup_learning_rate = resume_lr
            print("[PostTrain] learning rate overridden to", resume_lr, flush=True)
    if stage.get("action_std_range") is not None:
        from dexfly_training.exploration import limit_teacher_std

        limit_teacher_std(runner.alg, stage["action_std_range"])
        print("[Teacher] Action std bounds", stage["action_std_range"], flush=True)
    if stage.get("button_reset_completed_updates", False):
        runner.alg.completed_updates = 0
    if world_size > 1:
        print(
            f"[Tracking distributed] rank={rank}/{world_size} device={a.device} local_envs={a.num_envs} total_envs={a.num_envs * world_size}",
            flush=True,
        )
    if a.smoke and world_size > 1:
        import faulthandler

        faulthandler.dump_traceback_later(90, repeat=True)
    if stage.get("button_teacher", {}).get("mode") == "command_timed":
        from dexfly_training.hoi.reference_editor.runtime_checks import run_checks

        run_checks(env, runner, a.output)
        from dexfly_training.hoi.reference_editor.training_telemetry import (
            install_training_telemetry,
        )

        install_training_telemetry(env, runner, a.output / "button_update_metrics.jsonl")
    runner.learn(num_learning_iterations=a.iterations, init_at_random_ep_len=False)
    if os.environ.get("DEXFLY_TENSORBOARD_LOCAL_DIR") and rank == 0:
        import shutil

        runner.writer.flush()
        runner.writer.close()
        for event_file in Path(os.environ["DEXFLY_TENSORBOARD_LOCAL_DIR"]).glob(
            "events.out.tfevents.*"
        ):
            try:
                shutil.copy2(event_file, a.output / event_file.name)
            except OSError as exc:
                print(
                    f"[Tracking] TensorBoard copy deferred: {exc}; local file: {event_file}",
                    flush=True,
                )
    if getattr(env, "button_reference_editor", None) is not None:
        editor = env.button_reference_editor
        (a.output / "button_schedule_counts.json").write_text(
            json.dumps(
                {
                    "mode_samples": editor.mode_samples.tolist(),
                    "wait_starts": int(editor.wait_starts.item()),
                    "supported_releases": int(editor.supported_releases.item()),
                    "unsupported_returns": int(editor.unsupported_returns.item()),
                },
                indent=2,
            )
            + "\n"
        )
    if a.smoke and world_size > 1:
        faulthandler.cancel_dump_traceback_later()
    if cmd.sharpadex_full_pool is not None:
        cmd.sharpadex_full_pool.write_coverage()
    distributed_state_max_difference = None
    if world_size > 1:
        from dexfly_training.hoi.control.tracking_distributed import (
            state_max_difference,
        )

        distributed_state_max_difference = state_max_difference(runner.alg.policy)
        print(
            "[Tracking distributed] final model/buffer max difference:",
            distributed_state_max_difference,
            flush=True,
        )
        if a.smoke and distributed_state_max_difference > 1e-6:
            raise ValueError("Multi-rank smoke model/normalization states disagree")
    free_hand = ~cmd.object_present.bool()
    object_rewards_zero_for_free_hand = None
    hand_reward_zero_for_hoi = None
    actor_goal_mask_valid = None
    if free_hand.any() and stage["stage"] >= 2:
        from dexfly_training.hoi.control.environment import (
            contact_reward,
            final_object_reward,
            object_orientation_reward,
            object_position_reward,
        )

        rewards = [object_position_reward(env), object_orientation_reward(env), contact_reward(env)]
        if stage.get("final_object_reward"):
            rewards.append(final_object_reward(env))
        object_rewards_zero_for_free_hand = all(
            bool((reward[free_hand] == 0).all()) for reward in rewards
        )
        if not object_rewards_zero_for_free_hand:
            raise ValueError("Object rewards must be zero for free hand references")
    if stage.get("reward_mode") == "mixed_goal":
        from dexfly_training.hoi.control.environment import (
            free_hand_reward,
            goal_lift_hold_reward,
        )

        hand_reward_zero_for_hoi = bool((free_hand_reward(env)[~free_hand] == 0).all())
        if not hand_reward_zero_for_hoi:
            raise ValueError("HOI hand mimic reward must be zero")
        if free_hand.any() and not bool((goal_lift_hold_reward(env)[free_hand] == 0).all()):
            raise ValueError("Free-hand lift goal reward must be zero")
    if a.smoke and (
        stage.get("actor_goal_reference_only") or stage.get("actor_seed_goal_reference_only")
    ):
        from dexfly_training.hoi.control.tracking_environment import (
            tracking_actor_reference,
        )
        from dexfly_training.hoi.control.tracking_reference import (
            GROUPS,
            unpack_reference,
        )

        features, mask, valid = unpack_reference(tracking_actor_reference(env), env.cfg.tracking_frames)
        expected_joint = bool(stage.get("actor_seed_goal_reference_only"))
        contact_goal = bool(stage.get("actor_contact_goal_only"))
        hoi = ~free_hand
        checks = {
            "hoi_joint_is_only_seed": bool((mask[hoi, 0, GROUPS["joint"]] == expected_joint).all()),
            "hoi_no_wrist_at_goal": bool(
                (~mask[hoi, 0, GROUPS["wrist_position"]]).all()
                and (~mask[hoi, 0, GROUPS["wrist_rotation"]]).all()
            ),
            "hoi_no_future_joint": bool((~mask[hoi, 1:, GROUPS["joint"]]).all()),
            "hoi_no_future_object_goal": bool(
                (~mask[hoi, 1:, GROUPS["object_position"]]).all()
                and (~mask[hoi, 1:, GROUPS["object_rotation"]]).all()
            ),
            "hoi_no_future_wrist": bool(
                (~mask[hoi, 1:, GROUPS["wrist_position"]]).all()
                and (~mask[hoi, 1:, GROUPS["wrist_rotation"]]).all()
            ),
            "hoi_no_future_twist": bool((~mask[hoi, 1:, GROUPS["object_twist"]]).all()),
            "hoi_no_uncommanded_tip_targets": bool(
                contact_goal or (~mask[hoi, :, GROUPS["tips_object"]]).all()
            ),
            "contact_only_static_tip_tokens": bool(
                not contact_goal
                or (
                    (~mask[hoi, 2:, GROUPS["tips_object"]]).all()
                    and mask[hoi, 0, GROUPS["tips_object"]].any(-1).all()
                    and mask[hoi, 1, GROUPS["tips_object"]].any(-1).all()
                )
            ),
            "no_future_validity": bool(
                (~valid[hoi, 2:]).all() and (contact_goal or (~valid[hoi, 1:]).all())
            ),
            "free_hand_joint_visible": bool(mask[free_hand, 0, GROUPS["joint"]].all()),
        }
        actor_goal_mask_valid = all(checks.values())
        if not actor_goal_mask_valid:
            raise ValueError(
                f"Goal-only actor reference validation failed: {[key for key, value in checks.items() if not value]}"
            )
    contact_summary = None
    if stage["stage"] >= 2 and stage.get("force_weight", 0) > 0 and (~free_hand).any():
        from dexfly_training.hoi.control.environment import contact_reward

        scores = contact_reward(env)[~free_hand]
        contact_summary = {
            "reduction": "mean_of_five_finger_scores_per_env",
            "object_envs": scores.numel(),
            "min": float(scores.min()),
            "max": float(scores.max()),
            "finite": bool(torch.isfinite(scores).all()),
        }
    (a.output / "runtime_validation.json").write_text(
        json.dumps(
            {
                "action_dim": action_dim,
                "actor_width": actor_width,
                "critic_width": critic_width,
                "world_size": world_size,
                "rank": rank,
                "total_num_envs": a.num_envs * world_size,
                "distributed_state_max_difference": distributed_state_max_difference,
                "goal_fields_finite": bool(torch.isfinite(goals(env)["packed"]).all()),
                "final_contact_scores": contact_summary,
                "iterations": a.iterations,
                "tracking_no_wrist_xy": bool(stage.get("tracking", {}).get("no_wrist_xy", False)),
                "tracking_no_wrist_xyz": bool(stage.get("tracking", {}).get("no_wrist_xyz", False)),
                "spatial_curriculum_scale": getattr(cmd, "spatial_curriculum_scale", 1.0),
                "spatial_translation_range_actual_m": [
                    cmd.spatial_translation.amin(0).tolist(),
                    cmd.spatial_translation.amax(0).tolist(),
                ],
                "spatial_yaw_range_actual_rad": [
                    float(cmd.spatial_yaw.min()),
                    float(cmd.spatial_yaw.max()),
                ],
                "wrist_offset_sampled_range_actual": [
                    cmd.wrist_offset.amin(0).tolist(),
                    cmd.wrist_offset.amax(0).tolist(),
                ],
                "wrist_offset_scale_range": [
                    float(cmd.wrist_offset_scale.min()),
                    float(cmd.wrist_offset_scale.max()),
                ],
                "hoi_envs": int(cmd.object_present.sum()),
                "free_hand_envs": int(free_hand.sum()),
                "object_rewards_zero_for_free_hand": object_rewards_zero_for_free_hand,
                "hand_reward_zero_for_hoi": hand_reward_zero_for_hoi,
                "actor_goal_mask_valid": actor_goal_mask_valid,
                "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()
                if str(env.device).startswith("cuda")
                else 0,
            },
            indent=2,
        )
        + "\n"
    )
    wrapped.close()
except BaseException:
    import traceback

    traceback.print_exc()
    code = 1
finally:
    sys.stdout.flush()
    sys.stderr.flush()
os._exit(code)
