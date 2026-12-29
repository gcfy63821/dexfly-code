# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportOptionalMemberAccess=false, reportCallIssue=false
# ruff: noqa: E402, E501
"""Stable grasp PPO from an existing H8x129 student; no object actor input."""

import argparse
import json
import os
import time
from pathlib import Path

from isaaclab.app import AppLauncher
from dexfly_training.checkpoint_io import teacher_settings

p = argparse.ArgumentParser()
for key in ("student", "manifest", "output"):
    p.add_argument("--" + key, type=Path, required=True)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--updates", type=int, default=64)
p.add_argument("--critic-warmup", type=int, default=5)
p.add_argument("--resume-rl", type=Path)
p.add_argument("--start-episode", type=int, default=0)
p.add_argument("--common-step-offset", type=int, default=0)
p.add_argument("--teacher", type=Path, required=True)
p.add_argument(
    "--robot-usd", type=Path, help="Sharpa USD asset; defaults to this recipe's settings"
)
p.add_argument(
    "--nominal",
    action="store_true",
    help="Use the existing fixed-evaluation physical settings for a randomization ablation",
)
p.add_argument("--evaluate", action="store_true", help="Score deterministic 30-frame handoff and HOLD5; no updates")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
if a.evaluate:
    if a.resume_rl:
        p.error("Evaluation only loads the actor")
    a.nominal = True
    a.updates = 1  # number of passes through the scene bank
T = a.teacher
rows = json.loads(a.manifest.read_text())
n = len(rows)
if a.output.exists():
    raise ValueError("Use a new output directory")
a.output.mkdir(parents=True)
refs = a.output / "references.json"
refs.write_text(json.dumps([r["reference"] for r in rows]))
os.environ.update(
    SHARPA_N_EPISODES=str(n),
    SHARPA_MIXED_REFERENCE_FILE=str(refs),
    SHARPA_SEQUENCE_FILE=str(refs),
    SHARPA_DATA_ROOT=os.environ.get("SHARPA_DATA_ROOT", str(Path(__file__).resolve().parents[2] / "data")),
    SHARPA_WRIST_RANDOM="0",
)
settings = teacher_settings(T)
settings["robot_usd"] = str(
    a.robot_usd
    or json.loads((Path(__file__).parent / "configs" / "robot.json").read_text())["robot_usd"]
)
if not Path(settings["robot_usd"]).is_absolute():
    settings["robot_usd"] = str((Path(__file__).resolve().parents[2] / settings["robot_usd"]).resolve())
if not Path(settings["robot_usd"]).is_file():
    raise FileNotFoundError(settings["robot_usd"])
from .student_recipe import student_stage

stage = student_stage(settings)
if a.nominal:
    stage.update(
        control_dr=False,
        control_dr_profile=None,
        action_delay_max_steps=0,
        reference_random_start=False,
        reference_start_max_fraction=1.0,
        initialization_curriculum_steps=0,
        initialization_curriculum_offset_steps=0,
        initialization_start_fraction=0.0,
        open_hand_reset_probability=0.0,
        open_hand_reset_pause_steps=0,
        object_reset_position_noise_m=0.0,
        object_reset_yaw_noise_rad=0.0,
        object_reset_noise_probability=1.0,
        object_reset_noise_curriculum={},
        spatial_augmentation={"translation_m": [0.0, 0.0, 0.0], "yaw_rad": 0.0},
        wrist_offset={"probability": 0.0},
    )
    for key in ("object_pose_dr", "object_mass_dr_kg", "dexcanvas_mass_dr_kg"):
        stage.pop(key, None)
        settings.pop(key, None)
    settings["stage"] = stage
(a.output / "recipe.json").write_text(
    json.dumps(
        dict(
            arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
            stage=stage,
            actor_observation="H8x129: original feedback107 + fixed desired finger q22; no object state or pose goal",
            reward="(two_contacts + frozen*(4*retained + 2*two_contacts*clamp(height/.02,0,1)) - 2*excess_force20N - .02*action_delta)/30 + terminal 10*HOLD5",
            learning="deterministic evaluation" if a.evaluate else "pure PPO; full finite episode gamma=1 lambda=1; only 30 student-control frames have policy gradients",
            actor_lr=3e-6,
            critic_lr=3e-4,
            initial_latent_std=0.04,
            epochs=3,
            actor_batch=512,
            critic_batch=1024,
            optimizer=None if a.evaluate else "restored PPO optimizer/critic/log_std"
            if a.resume_rl
            else "new PPO optimizer/critic/log_std; DAgger student weights and action mapping inherited",
            challenge="same as paired eval: T-5, 30 policy frames, fixed PD targets, 8cm lift/5cm translation, 180 post frames",
            teacher_used_for_training=False,
        ),
        indent=2,
    )
)
app = AppLauncher(a)
env = None
try:
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import parse_env_cfg

    import dexfly_training.hoi.tasks  # noqa: F401
    from dexfly_training.hoi.interaction.command_ablation_metrics import (
        score_episode,
    )
    from dexfly_training.hoi.interaction.grasp_student import grasp_observation
    from dexfly_training.hoi.interaction.handoff_context import HandoffQContext
    from dexfly_training.hoi.control.environment import (
        _contact,
        _object_contact_by_finger,
    )
    from dexfly_training.hoi.control.tracking_environment import configure_tracking
    from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.contact_teacher import (
        configure_contact_teacher,
    )
    from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.tactile_pattern_teacher import (
        tactile_actor_state,
    )

    from dexfly_training.evaluation_inputs import schedule
    from .joint_prompt_learner import StablePPO, stable_reward
    from dexfly_training.runtime import ResetRuntime

    torch.set_num_threads(1)
    torch.manual_seed(a.seed + a.start_episode)
    np.random.seed(a.seed + a.start_episode)
    form_steps, switch_values = schedule(rows)
    if form_steps:
        raise ValueError("Pilot manifest requires precontact mode")
    cfg = parse_env_cfg("Sharpa-Hand-Local-v0", device=a.device, num_envs=n)
    cfg.seed = a.seed
    configure_contact_teacher(cfg, None, settings["robot_usd"], settings, physical_reset=True)
    configure_tracking(cfg, stage)
    cfg.commands.reference.random_start = False
    for name in ("reference_done", "time_out", "dropped"):
        if hasattr(cfg.terminations, name):
            setattr(cfg.terminations, name, None)
    env = gym.make("Sharpa-Hand-Local-v0", cfg=cfg).unwrapped
    wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
    cmd = env.command_manager.get_term("reference")
    robot = cmd.robot
    hand = env.action_manager.get_term("hand")
    device = env.device
    robot.write_joint_limits_to_sim(
        torch.tensor([[[-314.159, 314.159]] * 3], device=device).expand(n, -1, -1).contiguous(),
        joint_ids=cmd.wrist_ids[3:],
    )
    saved = torch.load(a.student, map_location="cpu", weights_only=False)
    meta = saved["metadata"]
    assert (
        meta["frame_width"] == 129
        and meta["history_length"] == 8
        and meta["context_mode"] == "desired_q"
    )
    assert meta["joint_names"] == settings["joint_names"]
    scale = hand._scale.reshape(-1)[-22:]
    offset = hand._offset.reshape(-1)[-22:]
    torch.testing.assert_close(torch.as_tensor(saved["action_scale"], device=device), scale)
    torch.testing.assert_close(torch.as_tensor(saved["action_offset"], device=device), offset)
    reset = ResetRuntime(env, wrapped, rows, settings, a.seed, False, a.output)
    reset.episode = a.start_episode
    env.common_step_counter = a.common_step_offset
    context = HandoffQContext(scale, offset)
    context.reset(torch.tensor([r["desired_q"] for r in rows], device=device))
    switch = torch.tensor(switch_values, device=device)
    stops = switch + 30
    lengths = stops + 180
    horizon = int(lengths.max())
    first_stop = min(switch_values) + 30
    frozen = torch.zeros(n, dtype=torch.bool, device=device)
    fixed = torch.zeros(n, 22, device=device)
    anchor = torch.zeros(n, 6, device=device)
    freeze_z = torch.zeros(n, device=device)
    tick = 0
    base_update = cmd._update_command
    base_apply = hand.apply_actions

    def drive_frozen_wrist():
        # Every mask entry becomes true exactly at its predetermined stop and
        # stays true until reset (tick=0). Avoid a device synchronization at
        # every physics callback; the per-environment mask below is unchanged.
        if tick >= first_stop:
            age = (tick - stops + 1).float() / 30.0

            def smooth(t):
                return t.clamp(0, 1).square() * (3 - 2 * t.clamp(0, 1))

            target = anchor.clone()
            target[:, 2] += 0.08 * smooth(age)
            target[:, 0] += 0.05 * smooth(age - 1)
            current = robot.data.joint_pos_target[:, cmd.wrist_ids].clone()
            robot.set_joint_position_target(
                torch.where(frozen[:, None], target, current), joint_ids=cmd.wrist_ids
            )

    def update_wrist():
        base_update()
        fraction = ((tick + 1) / switch.clamp_min(1).float()).clamp(0, 1)
        target = robot.data.joint_pos_target[:, cmd.wrist_ids].clone()
        target[:, 2] += 0.08 * (1 - fraction.square() * (3 - 2 * fraction))
        robot.set_joint_position_target(target, joint_ids=cmd.wrist_ids)
        drive_frozen_wrist()

    def apply_hand():
        base_apply()
        drive_frozen_wrist()
        if tick >= first_stop:
            current = robot.data.joint_pos_target[:, cmd.hand_ids].clone()
            robot.set_joint_position_target(
                torch.where(frozen[:, None], fixed, current), joint_ids=cmd.hand_ids
            )

    cmd._update_command = update_wrist
    hand.apply_actions = apply_hand
    hold_count = torch.zeros(n, device=device)
    low_run = torch.zeros(n, device=device)
    max_low = torch.zeros(n, device=device)

    def critic_input(groups, step):
        # Privileged information never enters history or actor.forward.
        timing = torch.stack(
            (
                (step - switch).float() / 210.0,
                frozen.float(),
                hold_count / 150.0,
                low_run / 6.0,
                max_low / 6.0,
                freeze_z,
            ),
            -1,
        )
        return torch.cat(
            (
                groups["critic"],
                context.q
                if hasattr(context, "q")
                else torch.tensor([r["desired_q"] for r in rows], device=device),
                ((fixed - offset) / scale) * frozen[:, None],
                timing,
            ),
            -1,
        )

    if a.evaluate:
        from dexfly_interface.interface_student import InterfaceStudent
        actor = InterfaceStudent("contact_establishment_q", 8).to(device).eval()
        actor.load_state_dict(saved["student_state_dict"])
    learner = None
    started = time.time()
    total_policy = 0
    audit = []
    for update in range(1, a.updates + 1):
        frozen.zero_()
        fixed.zero_()
        freeze_z.zero_()
        hold_count.zero_()
        low_run.zero_()
        max_low.zero_()
        tick = 0
        groups, _ = reset.reset()
        wrist = robot.data.joint_pos[:, cmd.wrist_ids].clone()
        wrist[:, 2] += 0.08
        robot.write_joint_state_to_sim(wrist, torch.zeros_like(wrist), joint_ids=cmd.wrist_ids)
        robot.set_joint_position_target(wrist, joint_ids=cmd.wrist_ids)
        env.sim.forward()
        env.scene.update(env.physics_dt)
        env.observation_manager.reset()
        groups = wrapped.get_observations()
        initial_z = (
            env.scene["object"].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
        ).clone()
        frame = context.append(grasp_observation(tactile_actor_state(env).clone(), 107))
        history = frame[:, None].expand(-1, 8, -1).clone()
        open_action = ((reset.open_q - offset) / scale).clamp(-1, 1)
        previous_raw = open_action.clone()
        if not a.evaluate and learner is None:
            learner = StablePPO(saved, critic_input(groups, 0).shape[-1], device, 3e-6, 3e-4, 0.04)
            if a.resume_rl:
                if a.student.resolve() != (a.resume_rl / "student.pt").resolve():
                    raise ValueError("Actor and PPO state must come from same checkpoint")
                learner.restore_rl(a.resume_rl)
            learner.save(
                a.output / "initial",
                dict(training="stable grasp PPO initial", no_object_actor_input=True),
            )
        buffer = []
        record = []
        total_reward = torch.zeros(n, device=device)
        successes = torch.zeros(n, dtype=torch.bool, device=device)
        for tick in range(horizon):
            cmd.clock_paused = False
            with torch.no_grad():
                newly = tick == stops
                if newly.any():
                    fixed[newly] = robot.data.joint_pos_target[newly][:, cmd.hand_ids]
                    anchor[newly] = robot.data.joint_pos[newly][:, cmd.wrist_ids]
                    freeze_z[newly] = (
                        env.scene["object"].data.root_pos_w[newly, 2]
                        - env.scene.env_origins[newly, 2]
                    )
                    frozen |= newly
                if a.evaluate:
                    raw = actor(history)
                else:
                    critic = critic_input(groups, tick)
                    raw, logprob, value = learner.act(history, critic)
                if not torch.isfinite(raw).all():
                    raise RuntimeError("Nonfinite action")
                applied = torch.where((tick < switch)[:, None], open_action, raw)
                applied = torch.where(
                    frozen[:, None], ((fixed - offset) / scale).clamp(-1, 1), applied
                )
                groups, _, done, _ = wrapped.step(applied)
                if done.any():
                    raise RuntimeError("Unexpected automatic reset")
                if (
                    frozen.any()
                    and (robot.data.joint_pos_target[frozen][:, cmd.hand_ids] - fixed[frozen])
                    .abs()
                    .max()
                    > 1e-6
                ):
                    raise RuntimeError("Frozen PD target changed")
                contacts = _object_contact_by_finger(env)
                if contacts.ndim == 3:
                    contacts = contacts.norm(dim=-1)
                tips = _contact(env)
                obj = env.scene["object"].data
                z = obj.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
                height = z - torch.where(frozen, freeze_z, initial_z)
                reward, retained, over = stable_reward(
                    contacts, tips, height, frozen, applied, previous_raw
                )
                hold_active = (tick >= stops + 30) & (tick < lengths)
                hold_count += retained * hold_active
                low_run = torch.where(hold_active & (height < 0.01), low_run + 1, 0.0)
                max_low = torch.maximum(max_low, low_run)
                ending = tick + 1 == lengths
                success = (hold_count >= 143) & (max_low < 6)
                successes |= ending & success
                reward += 10.0 * (ending & success)
                valid = (tick >= switch) & (tick < lengths)
                policy_valid = valid & ~frozen
                total_reward += reward * valid
                # MC returns at complete task termination; no unobserved tail.
                if not a.evaluate:
                    buffer.append(
                        dict(
                            history=history,
                            critic=critic,
                            action=raw,
                            log_prob=logprob,
                            value=value,
                            next_value=torch.zeros_like(value),
                            reward=reward,
                            terminal=ending,
                            valid=valid,
                            policy_valid=policy_valid,
                        )
                    )
                frame = grasp_observation(tactile_actor_state(env).clone(), 107)
                frame[:, 44:66] = applied
                history = torch.cat((history[:, 1:], context.append(frame)[:, None]), 1)
                previous_raw = applied.clone()
                if update == 1:
                    record.append(
                        {
                            k: v.cpu().numpy().copy()
                            for k, v in dict(
                                object_pose=torch.cat(
                                    (obj.root_pos_w - env.scene.env_origins, obj.root_quat_w), -1
                                ),
                                hand_q=robot.data.joint_pos[:, cmd.hand_ids],
                                tip_force_N=tips,
                                object_contact_N=contacts,
                            ).items()
                        }
                    )
        if update == 1:
            arrays = {k: np.stack([r[k] for r in record]) for k in record[0]}
            for i, row in enumerate(rows):
                stop = int(stops[i])
                count = int(lengths[i])
                post = {k: v[stop:count, i] for k, v in arrays.items()}
                post["initial_z"] = float(freeze_z[i])
                scores = score_episode(post, 1 / 30, 30, 180)
                if scores["hold_5s_success"] != bool(successes[i]):
                    raise RuntimeError("Training HOLD5 differs from existing evaluator")
                audit.append(dict(key=row["key"], **scores))
            (a.output / "first_episode_scoring_audit.json").write_text(json.dumps(audit, indent=2))
        if a.evaluate:
            break
        batch = {k: torch.stack([r[k] for r in buffer]) for k in buffer[0]}
        if not all(torch.isfinite(v).all() for v in batch.values()):
            raise RuntimeError("Nonfinite rollout")
        metrics = learner.update_episode(batch, critic_only=update <= a.critic_warmup)
        assert metrics["policy_transitions"] == 30 * n and metrics["value_transitions"] == 210 * n
        total_policy += metrics["policy_transitions"]
        metrics.update(
            seed=a.seed,
            local_update=update,
            elapsed_s=time.time() - started,
            episodes=update * n,
            total_policy_transitions=total_policy,
            rollout_hold5=int(successes.sum()),
            mean_episode_reward=float(total_reward.mean()),
            dexonomy_hold5=sum(
                bool(successes[i]) for i, r in enumerate(rows) if r["source"] == "dexonomy"
            ),
            hoi_hold5=sum(
                bool(successes[i]) for i, r in enumerate(rows) if r["source"] != "dexonomy"
            ),
        )
        with (a.output / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(metrics) + "\n")
        (a.output / "status.json").write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics), flush=True)
        if update % 16 == 0 or update == a.updates:
            learner.save(
                a.output / f"update_{update:04d}",
                dict(
                    training="stable grasp PPO",
                    no_object_actor_input=True,
                    rl_seed=a.seed,
                    rl_manifest=str(a.manifest),
                    rl_updates=learner.updates,
                    rl_goal="stable grasp scored in reward only",
                ),
            )
    (a.output / "complete.json").write_text(
        json.dumps(
            dict(episodes=n, hold5=int(successes.sum()), seed=a.seed, updates=0,
                 mode="deterministic_30", checkpoint=str(a.student))
            if a.evaluate else dict(
                updates=a.updates,
                episodes=n * a.updates,
                checkpoint=str(a.output / f"update_{a.updates:04d}/student.pt"),
                elapsed_s=time.time() - started,
                seed=a.seed,
                total_ppo_updates=learner.updates,
                common_step_counter=int(env.common_step_counter),
                next_episode=reset.episode,
            ),
            indent=2,
        )
    )
except BaseException as exc:
    import traceback

    (a.output / "failed.json").write_text(
        json.dumps(dict(error=repr(exc), traceback=traceback.format_exc()), indent=2)
    )
    raise
finally:
    if env is not None:
        env.close()
    app.app.close()
