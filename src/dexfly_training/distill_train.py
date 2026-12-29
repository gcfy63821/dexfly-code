# pyright: reportCallIssue=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# ruff: noqa: E402, E501
"""Full-episode 129D contact establishment; reuse the deployed contact DAgger+PPO learner."""

import argparse
import json
import os
import time
from pathlib import Path

from isaaclab.app import AppLauncher
from dexfly_training.checkpoint_io import teacher_agent, teacher_settings

p = argparse.ArgumentParser()
for key in ("teacher", "manifest", "output"):
    p.add_argument("--" + key, type=Path, required=True)
p.add_argument(
    "--robot-usd", type=Path, help="Sharpa USD asset; defaults to this recipe's settings"
)
p.add_argument("--algorithm", choices=["mixed", "dexx"], required=True)
p.add_argument("--student-init", type=Path, help="Optional pretrained actor")
p.add_argument("--grasp-curriculum", action="store_true")
p.add_argument("--sweep", type=int, default=0)
p.add_argument("--episodes", type=int, default=20)
p.add_argument("--approach-lift-m", type=float)
p.add_argument("--beta-floor", type=float, default=0.0)
p.add_argument("--replay-path", type=Path)
p.add_argument("--replay-capacity", type=int, default=200000)
p.add_argument("--context", choices=["initial_q", "desired_q", "handoff_q"], default="initial_q")
p.add_argument(
    "--episode-offset",
    type=int,
    default=0,
    help="Completed full rounds; continue reset seeds and round names",
)
p.add_argument(
    "--warmstart",
    action="store_true",
    help="Load actor only from student-init; new mixed PPO critic/optimizer",
)
p.add_argument("--common-step-offset", type=int, default=0)
p.add_argument("--history", type=int, choices=[8, 32], default=8)
p.add_argument("--wrist-perturb", action="store_true")
p.add_argument("--raw-labels", action="store_true")
p.add_argument("--resume", type=Path)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--architecture", choices=["transformer"])
p.add_argument("--paired-left", action="store_true", help="Train a mirrored left actor from the same right DAgger replay")
p.add_argument("--symmetry-mapping", type=Path, default=Path(__file__).resolve().parents[2] / "assets/symmetry_mapping.yaml")
p.add_argument("--beta-rounds-per-stage", type=int, default=0)
p.add_argument(
    "--reference-label-table",
    type=Path,
    help="Optional original kinematic targets indexed on the execution clock; replaces expert labels and beta mixture targets",
)
p.add_argument(
    "--collect-teacher-only",
    action="store_true",
    help="Collect fixed teacher rollouts for offline BC; no student optimization",
)

AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
if a.algorithm != "dexx" or a.context != "desired_q" or a.history != 8:
    p.error("This recipe supports dexx DAgger with desired_q and H8x129")
if a.architecture not in (None, "transformer"):
    p.error("Only the released MLP and paired Transformer architectures are supported")
if a.paired_left and a.architecture != "transformer":
    p.error("Paired left distillation uses the H8x129 Transformer")
if a.collect_teacher_only and (a.algorithm != "dexx" or a.resume or a.warmstart):
    raise ValueError("Teacher collection uses dexx interface without resume/warmstart")
if a.reference_label_table and (a.algorithm != "dexx" or a.collect_teacher_only):
    raise ValueError("Reference supervision is online dexx only")
if a.warmstart and (a.resume or not a.architecture or a.algorithm != "mixed"):
    raise ValueError("Warmstart is architecture mixed actor initialization only")
if a.output.exists():
    raise ValueError("Output already exists")
a.output.mkdir(parents=True)
rows = json.loads(a.manifest.read_text())
paths = [r["reference"] for r in rows]
modes = {r["rollout_mode"] for r in rows}
if len(modes) != 1:
    raise ValueError("Mixed reference pause modes in one scene")
mode = next(iter(modes))
if a.approach_lift_m is None:
    a.approach_lift_m = 0.08 if mode == "precontact" else 0.0
form_steps = 30 if mode == "legacy" else 0
from .dagger import BETAS, DaggerLearner, execute_action, replay_values

if a.architecture and a.beta_rounds_per_stage:
    a.sweep = min(4, a.episode_offset // a.beta_rounds_per_stage)
beta = max(a.beta_floor, BETAS[a.sweep]) if a.algorithm == "dexx" else 0.0
if a.algorithm == "dexx" and a.replay_path is None:
    if a.resume:
        p.error("Provide the original --replay-path when resuming DAgger")
    a.replay_path = a.output / "replay.pt"
refs = a.output / "references.json"
refs.write_text(json.dumps(paths))
os.environ.update(
    SHARPA_N_EPISODES=str(len(paths)),
    SHARPA_MIXED_REFERENCE_FILE=str(refs),
    SHARPA_SEQUENCE_FILE=str(refs),
    SHARPA_DATA_ROOT=os.environ.get("SHARPA_DATA_ROOT", str(Path(__file__).resolve().parents[2] / "data")),
    SHARPA_WRIST_RANDOM="0",
)
settings = teacher_settings(a.teacher)
settings["robot_usd"] = str(
    a.robot_usd
    or json.loads((Path(__file__).parent / "configs" / "robot.json").read_text())["robot_usd"]
)
if not Path(settings["robot_usd"]).is_absolute():
    settings["robot_usd"] = str((Path(__file__).resolve().parents[2] / settings["robot_usd"]).resolve())
if not Path(settings["robot_usd"]).is_file():
    raise FileNotFoundError(settings["robot_usd"])
from .student_recipe import grasp_curriculum, student_stage

stage = student_stage(settings)
(a.output / "recipe.json").write_text(
    json.dumps(
        dict(
            arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
            stage=stage,
            rollout_mode=mode,
            teacher_labels="original kinematic reference after scripted prefix"
            if a.reference_label_table
            else "raw teacher after scripted prefix; all prefix excluded",
            algorithm=a.algorithm,
            sweep=a.sweep,
            beta=beta,
            supervised_replay_epochs=5 if a.algorithm == "dexx" else 0,
            supervised_replay_batch=512 if a.algorithm == "dexx" else 0,
            supervised_lr=5e-5 if a.algorithm == "dexx" else None,
            rollout_steps=32,
            epochs=3 if a.algorithm == "mixed" else 5,
            batch_size=(512 if a.architecture else 4096) if a.algorithm == "mixed" else 512,
            actor_lr=3e-6 if a.algorithm == "mixed" else 5e-5,
            critic_lr=3e-4 if a.algorithm == "mixed" else None,
            critic_warmup=5 if a.algorithm == "mixed" else 0,
            lambda_dagger=0.9 - 0.4 * a.sweep / 4 if a.algorithm == "mixed" else 1.0,
            anneal_unit="full_data_sweep",
            form_steps=form_steps,
            hold_steps=30,
            release_steps=0,
            open_init_probability=1.0,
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
    from dexfly_training.hoi.interaction.grasp_student import grasp_observation
    from dexfly_training.hoi.interaction.handoff_context import HandoffQContext
    from dexfly_training.hoi.interaction.interface_student import (
        initialize_interface,
    )
    from dexfly_training.hoi.control.environment import (
        _contact,
        _object_contact_by_finger,
    )
    from dexfly_training.hoi.control.tracking_environment import configure_tracking
    from dexfly_training.hoi.control.tracking_policy import TrackingOnPolicyRunner
    from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.contact_teacher import (
        configure_contact_teacher,
    )
    from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.tactile_pattern_teacher import (
        tactile_actor_state,
    )

    from dexfly_training.runtime import ResetRuntime

    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cfg = parse_env_cfg("Sharpa-Hand-Local-v0", device=a.device, num_envs=len(rows))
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
    cmd.robot.write_joint_limits_to_sim(
        torch.tensor([[[-314.159, 314.159]] * 3], device=env.device)
        .expand(len(rows), -1, -1)
        .contiguous(),
        joint_ids=cmd.wrist_ids[3:],
    )
    runner = TrackingOnPolicyRunner(
        wrapped,
        teacher_agent(a.teacher),
        log_dir=None,
        device=env.device,
    )
    runner.load(str(a.teacher), load_optimizer=False)
    runner.alg.policy.requires_grad_(False)
    runner.alg.policy.eval()
    teacher = runner.get_inference_policy(device=env.device)
    resumed_updates = 0
    if a.resume:
        resumed_updates = int(
            torch.load(a.resume / "rl_state.pt", map_location="cpu", weights_only=False)["updates"]
        )
    resume_steps = (
        int(json.loads((a.resume.parent / "complete.json").read_text())["control_steps"])
        if a.resume
        else a.common_step_offset
    )
    env.common_step_counter = resume_steps
    reset = ResetRuntime(
        env,
        wrapped,
        rows,
        settings,
        a.seed,
        a.wrist_perturb,
        a.output,
        approach_lift_m=a.approach_lift_m,
    )
    initial_cpu_rng = torch.get_rng_state()
    initial_cuda_rng = torch.cuda.get_rng_state_all()
    groups, remaining = reset.reset()
    if not cmd.cfg.original_clock_grid:
        raise ValueError("Prepared timing expects original_clock_grid")
    if cmd.valid_steps.tolist() != [r["reference_control_steps"] for r in rows]:
        raise ValueError("Prepared reference lengths differ from runtime")
    switch = torch.tensor(
        [r["switch_frame"] if mode == "precontact" else 30 for r in rows], device=env.device
    )
    if mode == "precontact":
        for i, r in enumerate(rows):
            episode = cmd.episodes[i]
            grid = np.minimum(
                float(episode.time[0]) + np.arange(int(cmd.valid_steps[i])) * env.step_dt,
                float(episode.time[-1]),
            )
            if int(np.argmin(abs(grid - r["contact_seconds"]))) - 5 != int(switch[i]):
                raise ValueError("Contact time grid mismatch")
    # Execute the frozen teacher under this shard's exact reset distribution
    # before collecting any student transitions. No stage or source exclusion.
    probe_steps = min(180, int(remaining.max()) + form_steps + 30)
    probe = torch.zeros((len(rows), 3), device=env.device)
    probe_hand = env.action_manager.get_term("hand")
    flex = [
        i
        for i, n in enumerate(settings["joint_names"])
        if any(v in n for v in ("_FE", "_PIP", "_DIP"))
    ]
    for tick_probe in range(probe_steps):
        cmd.clock_paused = tick_probe < form_steps
        with torch.no_grad():
            label = teacher(groups).clamp(-1, 1)
            if not torch.isfinite(label).all():
                raise RuntimeError("Teacher preflight produced nonfinite action")
            contact = _object_contact_by_finger(env)
            if contact.ndim == 3:
                contact = contact.norm(dim=-1)
            target = probe_hand._offset + probe_hand._scale * label
            opening = (
                (cmd.robot.data.joint_pos[:, cmd.hand_ids][:, flex] - target[:, flex]).mean(-1)
                > 0.05
            ) & (contact > 0.5).any(-1)
            if True:
                fixed = ((reset.open_q - probe_hand._offset) / probe_hand._scale).clamp(-1, 1)
                label = torch.where((tick_probe < switch)[:, None], fixed, label)
            groups, _, done, _ = wrapped.step(label)
            if done.any():
                raise RuntimeError("Teacher preflight auto-reset")
            probe[:, 0] += (contact > 0.5).any(-1)
            probe[:, 1] += opening
            probe[:, 2] += (
                env.scene["object"].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
                < cmd.object_reference_pos[:, 2] - 0.08
            )
    (a.output / "teacher_probe.json").write_text(
        json.dumps(
            dict(
                frames=probe_steps,
                scope="Frozen teacher diagnostic; scripted precontact approach for timed mode; not full-chain success",
                rollout_mode=mode,
                rows=[
                    dict(
                        key=r["key"],
                        contact_fraction=float(probe[i, 0] / probe_steps),
                        opening_under_contact_fraction=float(probe[i, 1] / probe_steps),
                        object_below_reference_fraction=float(probe[i, 2] / probe_steps),
                    )
                    for i, r in enumerate(rows)
                ],
            ),
            indent=2,
        )
    )
    reset.episode = 0
    env.common_step_counter = resume_steps
    torch.set_rng_state(initial_cpu_rng)
    torch.cuda.set_rng_state_all(initial_cuda_rng)
    groups, remaining = reset.reset()
    if a.resume or a.student_init:
        saved = torch.load(
            (a.resume / "student.pt") if a.resume else a.student_init,
            map_location="cpu",
            weights_only=False,
        )
    else:
        from .init_student import initialize

        saved = initialize(settings, a.seed)
        if not a.architecture:
            torch.save(saved, a.output / "initial_student.pt")
    if saved["metadata"]["joint_names"] != settings["joint_names"]:
        raise ValueError("Joint order mismatch")
    if not a.resume and not a.warmstart:
        if a.architecture:
            from dexfly_interface.history_models import build_model
            config = dict(history_length=a.history, width=128, layers=3, heads=4)
            saved["metadata"].update(architecture=a.architecture, architecture_config=config,
                history_length=a.history, frame_width=129, context_mode=a.context,
                initialization="fresh random actor; action mapping inherited")
            with torch.random.fork_rng():
                torch.manual_seed(a.seed)
                saved["student_state_dict"] = build_model(saved["metadata"]).state_dict()
            torch.save(saved, a.output / "initial_student.pt")
        elif saved["metadata"].get("interface") != "contact_establishment_q":
            saved = initialize_interface(saved, "contact_establishment_q", a.history)
        elif saved["metadata"].get("context_mode") != a.context:
            raise ValueError("Prepared H8x129 student context differs from requested context")
    if a.resume and saved["metadata"].get("context_mode", "initial_q") != a.context:
        raise ValueError("Context changed across shards")
    if saved["metadata"]["history_length"] != a.history:
        raise ValueError("History changed across shards")
    if a.warmstart and saved["metadata"]["context_mode"] != a.context:
        raise ValueError("Warmstart context differs")
    learner = DaggerLearner(saved, env.device, a.replay_capacity)
    learner_left = None
    if a.paired_left:
        from dexfly_training.hand_symmetry import HandSymmetry
        from .paired_dagger import update_paired
        symmetry = HandSymmetry(a.symmetry_mapping, env.device)
        left_saved = (
            torch.load(a.resume.parent / "left_final/student.pt", map_location="cpu", weights_only=False)
            if a.resume else saved
        )
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if str(env.device).startswith("cuda") else []):
            learner_left = DaggerLearner(left_saved, env.device, a.replay_capacity)
        learner_left.replay = learner.replay
    if a.resume and a.algorithm == "dexx":
        learner.restore(a.resume, a.replay_path)
        if learner_left is not None:
            learner_left.restore(a.resume.parent / "left_final", a.replay_path)
    if a.resume and a.algorithm == "mixed" and a.architecture:
        learner.restore(a.resume)
    if a.resume and a.algorithm == "mixed" and not a.architecture:
        state = torch.load(a.resume / "rl_state.pt", map_location=env.device, weights_only=False)
        learner.critic.load_state_dict(state["critic"])
        learner.log_std.data.copy_(state["log_std"])
        learner.optimizer.load_state_dict(state["optimizer"])
        learner.updates = state["updates"]
    hand = env.action_manager.get_term("hand")
    torch.testing.assert_close(learner.action_scale, hand._scale.reshape(-1)[-22:])
    torch.testing.assert_close(learner.action_offset, hand._offset.reshape(-1)[-22:])
    reference_labels = None
    if a.reference_label_table:
        reference_data = torch.load(
            a.reference_label_table, map_location=env.device, weights_only=False
        )
        if (
            reference_data["keys"] != [r["key"] for r in rows]
            or reference_data["joint_names"] != settings["joint_names"]
        ):
            raise ValueError("Reference label task/joint order mismatch")
        torch.testing.assert_close(
            torch.as_tensor(reference_data["action_scale"], device=env.device), learner.action_scale
        )
        torch.testing.assert_close(
            torch.as_tensor(reference_data["action_offset"], device=env.device),
            learner.action_offset,
        )
        reference_labels = reference_data["target"]
        if reference_labels.shape[1] < int(cmd.valid_steps.max()):
            raise ValueError("Reference label clock too short")
    context = HandoffQContext(learner.action_scale, learner.action_offset)

    def fresh_history():
        context_q = (
            cmd.robot.data.joint_pos[:, cmd.hand_ids]
            if a.context in ("initial_q", "handoff_q")
            else torch.tensor(
                [r["desired_q"] for r in rows], device=env.device, dtype=torch.float32
            )
        )
        if not torch.isfinite(context_q).all():
            raise ValueError("Nonfinite context")
        context.reset(context_q)
        (a.output / "context.json").write_text(
            json.dumps(
                dict(
                    mode=a.context, joint_names=settings["joint_names"], q=context_q.cpu().tolist()
                ),
                indent=2,
            )
        )
        frame = grasp_observation(tactile_actor_state(env).clone(), 107)
        if frame.shape != (len(rows), 107):
            raise ValueError("Actor feedback width differs")
        frame = context.append(frame)
        return frame[:, None].expand(-1, a.history, -1).clone()

    experiment_output = a.output
    for local_episode_index in range(a.episodes):
        episode_index = local_episode_index + a.episode_offset
        a.output = experiment_output / f"episode_{episode_index + 1:03d}"
        a.output.mkdir()
        a.sweep = min(
            4,
            ((a.episode_offset if a.architecture else resumed_updates) + local_episode_index)
            // a.beta_rounds_per_stage
            if a.beta_rounds_per_stage
            else episode_index * 5 // a.episodes,
        )
        beta = max(a.beta_floor, BETAS[a.sweep]) if a.algorithm == "dexx" else 0.0
        scales = {}
        if a.grasp_curriculum:
            scales = grasp_curriculum(cmd.cfg, env.common_step_counter, 1 - beta)
        reset.output = a.output
        reset.episode = episode_index
        torch.manual_seed(a.seed + episode_index)
        np.random.seed(a.seed + episode_index)
        groups, remaining = reset.reset()
        (experiment_output / "status.json").write_text(
            json.dumps(
                dict(
                    state="running",
                    episode=episode_index + 1,
                    episodes=a.episodes,
                    algorithm=a.algorithm,
                )
            )
        )
        history = fresh_history()
        tick = 0
        duration = remaining + form_steps + 30
        started = time.time()
        valid_samples = 0
        collected = []
        if a.collect_teacher_only:
            beta = 1.0

        def pregrasp_action():
            return (
                (reset.open_q - learner.action_offset) / learner.action_scale.clamp_min(1e-6)
            ).clamp(-1, 1)

        open_action = pregrasp_action()
        torch.testing.assert_close(
            open_action * learner.action_scale + learner.action_offset,
            reset.open_q,
            atol=1e-5,
            rtol=1e-5,
        )
        metadata = dict(
            beta_floor=a.beta_floor,
            pilot_episode=episode_index + 1,
            algorithm=a.algorithm,
            sweep=a.sweep,
            beta=beta,
            prefix_supervised=False,
            training_modes=["precontact", "legacy"],
            last_shard_mode=mode,
            rollout_start="T-5 with real approach history"
            if mode == "precontact"
            else "script FORM30 then reference frame0",
            scripted_approach_in_loss=False,
            training="contact establishment " + a.algorithm,
            interface="contact_establishment_q",
            student_observation=f"H{a.history}x129 proprioception+tactile plus fixed {a.context}",
            history_length=a.history,
            teacher_checkpoint=str(a.teacher),
            joint_names=settings["joint_names"],
            reference_count=len(rows),
            manifest=str(a.manifest),
            wrist_perturb="deployed_recipe_curriculum",
            open_init_probability=1.0,
            open_init="frame0 source-aware: Dexonomy native grasp opened; HOI 50pct contact/reference anchor opened, 50pct fixed teleop",
            context_mode=a.context,
            context_semantics="measured q at actual policy switch, fixed thereafter"
            if a.context == "handoff_q"
            else (
                "actual reset q"
                if a.context == "initial_q"
                else "desired q from measured contact or explicitly labelled reference fallback; fixed throughout episode"
            ),
            pregrasp_names=reset.names,
            hoi_dynamic_probability=0.5,
            opening_fraction_range=[0.2, 0.8],
            dexonomy_anchor="native last CLOSE frame by labelled grasp instance",
            teacher_label_override=False,
            real_hand_joint_limits=True,
            action_smoothing_alpha=float(env.cfg.v1_action_smoothing_alpha),
        )
        metadata.update(
            supervision="original reference" if reference_labels is not None else "teacher",
            reference_label_table=str(a.reference_label_table) if a.reference_label_table else None,
        )
        max_steps = int(duration.max())
        coverage = torch.zeros((len(rows), 4), device=env.device, dtype=torch.long)
        captured = torch.zeros(len(rows), device=env.device, dtype=torch.bool)
        handoff_history = torch.zeros_like(history)
        while tick < max_steps:
            update = learner.updates + 1
            batch_rows = []
            totals = torch.zeros(4, device=env.device)
            rollout_steps = min(32, max_steps - tick)
            for _ in range(rollout_steps):
                cmd.clock_paused = tick < form_steps
                critic = groups["critic"]
                with torch.no_grad():
                    if reference_labels is None:
                        label = teacher(groups).clamp(-1, 1)
                    else:
                        expected_frame = torch.minimum(
                            torch.full_like(remaining, max(0, tick - form_steps)), remaining
                        )
                        torch.testing.assert_close(cmd.time_step, expected_frame, atol=0, rtol=0)
                        label_frame = torch.minimum(cmd.time_step + 1, remaining)
                        label = reference_labels[
                            torch.arange(len(rows), device=env.device), label_frame
                        ]
                    newly = tick == switch
                    if newly.any():
                        handoff_history[newly] = history[newly]
                        captured |= newly
                        contact_at_handoff = _object_contact_by_finger(env)
                        if contact_at_handoff.ndim == 3:
                            contact_at_handoff = contact_at_handoff.norm(dim=-1)
                        with (a.output / "handoffs.jsonl").open("a") as f:
                            for i in newly.nonzero().flatten().tolist():
                                f.write(
                                    json.dumps(
                                        dict(
                                            key=rows[i]["key"],
                                            mode=mode,
                                            tick=tick,
                                            history_real_steps=min(tick + 1, a.history),
                                            reference_frame=int(cmd.time_step[i]),
                                            contact_at_switch=bool(
                                                (contact_at_handoff[i] > 0.5).any()
                                            ),
                                            q=cmd.robot.data.joint_pos[i, cmd.hand_ids]
                                            .cpu()
                                            .tolist(),
                                            previous_action=history[i, -1, 44:66].cpu().tolist(),
                                        )
                                    )
                                    + "\n"
                                )
                    action, log_prob, value = learner.act(history, critic)
                    applied = execute_action(
                        tick, switch, open_action, action, label, a.algorithm, beta
                    )
                    if a.collect_teacher_only:
                        torch.testing.assert_close(
                            applied[tick >= switch], label[tick >= switch], atol=0, rtol=0
                        )
                    next_groups, env_reward, done, _ = wrapped.step(applied)
                    if done.any():
                        raise RuntimeError("Unexpected automatic reset")
                    frame = grasp_observation(tactile_actor_state(env).clone(), 107)
                    frame[:, 44:66] = applied
                    frame = context.append(frame)
                    next_history = torch.cat((history[:, 1:], frame[:, None]), 1)
                    next_value = learner.value(next_groups["critic"])
                    force = _contact(env).norm(dim=-1)
                    over = ((force - 20).clamp_min(0) / 20).square().mean(-1)
                    reward = env_reward - 2 * over
                    physical_active = tick < duration
                    active = physical_active & (tick >= switch)
                    terminal = tick + 1 >= duration
                    transition = dict(
                        history=history,
                        critic=critic,
                        action=action,
                        log_prob=log_prob,
                        value=value,
                        next_value=next_value,
                        teacher_action=label,
                        reward=reward,
                        terminal=terminal,
                        valid=active,
                    )
                    if a.architecture and a.algorithm == "mixed":
                        transition.update(learner.last_extra)
                    batch_rows.append(transition)
                    contact = _object_contact_by_finger(env)
                    if contact.ndim == 3:
                        contact = contact.norm(dim=-1)
                    coverage[:, 0] += physical_active & (tick < form_steps)
                    coverage[:, 1] += (
                        physical_active & (tick >= form_steps) & (tick < remaining + form_steps)
                    )
                    coverage[:, 2] += physical_active & (tick >= remaining + form_steps)
                    coverage[:, 3] += physical_active & (tick < switch)
                    totals += torch.stack(
                        (
                            (reward * active).sum(),
                            (env_reward * active).sum(),
                            (force.mean(-1) * active).sum(),
                            ((contact > 0.5).any(-1) * active).sum(),
                        )
                    )
                    history, groups = next_history, next_groups
                tick += 1
                if tick % 120 == 0:
                    print(
                        json.dumps(dict(algorithm=a.algorithm, tick=tick, horizon=max_steps)),
                        flush=True,
                    )
            batch = {k: torch.stack([r[k] for r in batch_rows]) for k in batch_rows[0]}
            if not bool(batch["valid"].any()):
                with (a.output / "approach_only_rollouts.jsonl").open("a") as f:
                    f.write(
                        json.dumps(
                            dict(
                                tick=tick,
                                control_steps=int(env.common_step_counter),
                                rollout_steps=rollout_steps,
                            )
                        )
                        + "\n"
                    )
                continue
            if a.algorithm == "dexx":
                values = replay_values(batch)
                if a.collect_teacher_only:
                    collected.append({k: v.detach().cpu() for k, v in values.items()})
                else:
                    learner.replay.add(values)
                valid_samples += int(batch["valid"].sum())
                with (a.output / "rollout_metrics.jsonl").open("a") as f:
                    f.write(
                        json.dumps(
                            dict(
                                tick=tick,
                                beta=beta,
                                valid_samples=valid_samples,
                                contact_fraction=float(totals[3] / batch["valid"].sum()),
                                replay_size=learner.replay.size,
                            )
                        )
                        + "\n"
                    )
                continue
            lam = 0.9 - 0.4 * a.sweep / 4
            metrics = learner.update(
                batch,
                lam,
                epochs=3,
                batch_size=512 if a.architecture else 4096,
                critic_only=update <= 5,
            )
            valid_samples += int(batch["valid"].sum())
            means = (totals / batch["valid"].sum()).cpu().tolist()
            report = dict(
                rollout_mode=mode,
                invalid_transitions=int((~batch["valid"]).sum()),
                update=update,
                rollout_steps=rollout_steps,
                episode_tick=tick,
                completed_references=int((duration <= tick).sum()),
                control_steps=int(env.common_step_counter),
                lambda_dagger=lam,
                valid_samples=valid_samples,
                reward=means[0],
                object_reward=means[1],
                mean_tip_force_N=means[2],
                contact_fraction=means[3],
                history=a.history,
                elapsed_s=time.time() - started,
                **metrics,
            )
            with (a.output / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(report) + "\n")
            print(json.dumps(report), flush=True)
            if update % 25 == 0:
                learner.save(a.output / f"update_{update:04d}", metadata)
        torch.testing.assert_close(cmd.time_step, remaining)
        if not bool((cmd.held_steps >= 30).all()):
            raise RuntimeError("Reference hold did not complete")
        expected = torch.stack(
            (
                torch.full_like(remaining, form_steps),
                remaining,
                torch.full_like(remaining, 30),
                switch,
            ),
            1,
        )
        torch.testing.assert_close(coverage, expected)
        assert bool(captured.all()) and valid_samples == int((duration - switch).sum())
        torch.save(handoff_history.cpu(), a.output / "handoff_history.pt")
        if a.context == "handoff_q":
            (a.output / "context.json").write_text(
                json.dumps(
                    dict(
                        mode=a.context,
                        joint_names=settings["joint_names"],
                        q=context.q.cpu().tolist(),
                        capture_frames=switch.cpu().tolist(),
                    ),
                    indent=2,
                )
            )
        (a.output / "coverage.json").write_text(
            json.dumps(
                dict(
                    reference_count=len(rows),
                    completed_references=len(rows),
                    valid_transitions=valid_samples,
                    release_steps=0,
                    rows=[
                        dict(
                            key=r["key"],
                            mode=mode,
                            switch_frame=int(switch[i]),
                            scripted_approach_steps=int(coverage[i, 3]),
                            student_steps=int(duration[i] - switch[i]),
                            form_steps=int(coverage[i, 0]),
                            reference_steps=int(coverage[i, 1]),
                            hold_steps=int(coverage[i, 2]),
                            final_reference_frame=int(cmd.time_step[i]),
                            actual_held_steps=int(cmd.held_steps[i]),
                            complete=True,
                        )
                        for i, r in enumerate(rows)
                    ],
                ),
                indent=2,
            )
        )
        if a.collect_teacher_only:
            dataset = {k: torch.cat([part[k] for part in collected]) for k in ("history", "target")}
            if len(dataset["target"]) != valid_samples:
                raise RuntimeError("Teacher dataset lost transitions")
            torch.save(dataset, a.output / "teacher_data.pt")
            (a.output / "complete.json").write_text(
                json.dumps(
                    dict(
                        teacher_only=True,
                        teacher_action_exact_check=True,
                        student_optimized=False,
                        valid_samples=valid_samples,
                        control_steps=int(env.common_step_counter),
                        elapsed_s=time.time() - started,
                    )
                )
            )
            continue
        if a.algorithm == "dexx":
            if learner_left is None:
                metrics = learner.train_replay()
            else:
                metrics, left_metrics = update_paired(learner, learner_left, symmetry)
                metrics.update(left_metrics)
            report = dict(
                update=learner.updates,
                sweep=a.sweep,
                beta=beta,
                **scales,
                valid_samples=valid_samples,
                control_steps=int(env.common_step_counter),
                elapsed_s=time.time() - started,
                **metrics,
            )
            if a.architecture:
                report.update(
                    cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    architecture=a.architecture,
                )
            (a.output / "metrics.jsonl").write_text(json.dumps(report) + "\n")
            print(json.dumps(report), flush=True)
            learner.save_replay(a.replay_path)
        learner.save(a.output / "final", metadata)
        if learner_left is not None:
            learner_left.save(a.output / "left_final", {**metadata,
                "hand_side": "left", "symmetry_mapping": str(a.symmetry_mapping),
                "training_interaction": "mirrored right DAgger batches only; no left on-policy visits"})
        (a.output / "complete.json").write_text(
            json.dumps(
                dict(
                    updates=learner.updates,
                    local_updates=learner.updates - resumed_updates,
                    control_steps=int(env.common_step_counter),
                    completed_references=len(rows),
                    valid_samples=valid_samples,
                    checkpoint=str(a.output / "final/student.pt"),
                    elapsed_s=time.time() - started,
                ),
                indent=2,
            )
        )
    (experiment_output / "complete.json").write_text(
        json.dumps(
            dict(
                episodes=a.episodes,
                updates=learner.updates,
                checkpoint=None if a.collect_teacher_only else str(a.output / "final/student.pt"),
                teacher_only=a.collect_teacher_only,
            )
        )
    )
    (experiment_output / "status.json").write_text(
        json.dumps(dict(state="complete", episodes=a.episodes, updates=learner.updates))
    )

except BaseException as exc:
    import traceback

    traceback.print_exc()
    (a.output / "failed.json").write_text(
        json.dumps(dict(error=repr(exc), traceback=traceback.format_exc()), indent=2)
    )
    raise
finally:
    if env is not None:
        env.close()
    app.app.close()
