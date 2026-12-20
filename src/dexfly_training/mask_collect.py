"""Collect one full online DAgger sweep on a homogeneous training scene."""
import argparse
import json
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--teacher", type=Path, required=True)
parser.add_argument("--robot-usd", type=Path)
parser.add_argument("--arm", required=True)
parser.add_argument("--round", type=int, required=True)
parser.add_argument("--beta", type=float, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--common-step-offset", type=int, default=0)
parser.add_argument("--record-contact-trace", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not 0 <= args.beta <= 1 or not 1 <= args.round <= 20:
    parser.error("Expected beta in [0,1] and round in 1..20")
rows = json.loads(args.manifest.read_text())
mode = {r["rollout_mode"] for r in rows}
if len(mode) != 1:
    raise ValueError("One scene must use one rollout mode")
mode = next(iter(mode))
if args.output.exists():
    raise ValueError(f"Preserve previous scene: {args.output}")
args.output.mkdir(parents=True)
refs = args.output / "references.json"
refs.write_text(json.dumps([r["reference"] for r in rows]))
os.environ.update(SHARPA_N_EPISODES=str(len(rows)), SHARPA_MIXED_REFERENCE_FILE=str(refs),
                  SHARPA_SEQUENCE_FILE=str(refs), SHARPA_DATA_ROOT=os.environ.get("SHARPA_DATA_ROOT", str(Path(__file__).resolve().parents[2] / "data")),
                  SHARPA_WRIST_RANDOM="0")
teacher_path = args.teacher
settings = json.loads((teacher_path.parent / "params/hand_motion.json").read_text())
settings["robot_usd"] = str(args.robot_usd or json.loads(Path(__file__).with_name("teacher_settings.json").read_text())["robot_usd"])
if not Path(settings["robot_usd"]).is_absolute():
    settings["robot_usd"] = str((Path(__file__).resolve().parents[2] / settings["robot_usd"]).resolve())
stage = dict(settings["stage"])
stage.pop("button_teacher", None)
stage.update(grasp_library=None, schedule_ratios=[1., 0., 0.], real_hand_joint_limits=True)
(args.output / "recipe.json").write_text(json.dumps(dict(
    arm=args.arm, round=args.round, beta=args.beta, manifest=str(args.manifest),
    checkpoint=str(args.checkpoint), mode=mode, seed=args.seed,
    stage=stage, teacher=str(teacher_path),
    action_supervision="teacher on student-visited states before physics step",
    actor_control="beta*teacher + (1-beta)*student after switch; scripted pregrasp before switch",
    approach_lift_m=.08 if mode == "precontact" else 0.,
), indent=2) + "\n")

app = AppLauncher(args)
env = None
try:
    import numpy as np
    import torch
    import yaml
    import gymnasium as gym
    import dexfly_training.hoi.tasks
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from dexfly_training.hoi.system0_v1.sonic_environment import configure_sonic
    from dexfly_training.hoi.system0_v1.sonic_policy import SonicOnPolicyRunner
    from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.contact_teacher import configure_contact_teacher
    from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.tactile_pattern_teacher import tactile_actor_state
    from dexfly_training.hoi.interaction.grasp_student import grasp_observation
    from dexfly_training.runtime import ResetRuntime
    from dexfly_training.evaluation_inputs import schedule
    from dexfly_interface.masked_goal import IndependentGoalStudent, ARMS, sample_finger_mask, temporal_reference
    from .contact_capture import configure_contact_points, measure_contact_points

    torch.set_num_threads(1)
    torch.manual_seed(args.seed + args.round - 1)
    np.random.seed(args.seed + args.round - 1)
    if args.arm not in ARMS:
        raise ValueError(args.arm)
    cfg = parse_env_cfg("Sharpa-Hand-Local-v0", device=args.device, num_envs=len(rows))
    cfg.seed = args.seed + args.round - 1
    configure_contact_teacher(cfg, None, settings["robot_usd"], settings, physical_reset=True)
    configure_sonic(cfg, stage)
    if args.record_contact_trace:
        if args.beta != 1.0:
            raise ValueError("Teacher contact bank needs teacher-only beta=1")
        configure_contact_points(cfg)
    cfg.commands.reference.random_start = False
    for key in ("reference_done", "time_out", "dropped"):
        if hasattr(cfg.terminations, key):
            setattr(cfg.terminations, key, None)
    env = gym.make("Sharpa-Hand-Local-v0", cfg=cfg).unwrapped
    wrapped = RslRlVecEnvWrapper(env, clip_actions=1.)
    cmd = env.command_manager.get_term("reference")
    robot = cmd.robot
    hand = env.action_manager.get_term("hand")
    device = env.device
    robot.write_joint_limits_to_sim(torch.tensor([[[-314.159, 314.159]] * 3], device=device)
                                    .expand(len(rows), -1, -1).contiguous(),
                                    joint_ids=cmd.wrist_ids[3:])
    runner = SonicOnPolicyRunner(wrapped, yaml.safe_load((teacher_path.parent / "params/agent.yaml").read_text()),
                                 log_dir=None, device=device)
    runner.load(str(teacher_path), load_optimizer=False)
    runner.alg.policy.requires_grad_(False)
    runner.alg.policy.eval()
    teacher = runner.get_inference_policy(device=device)
    checkpoint_data = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint_data["student_state_dict"]
    student = IndependentGoalStudent(state["base.action_scale"], state["base.action_offset"], args.arm).to(device)
    student.load_state_dict(state)
    student.eval().requires_grad_(False)
    torch.testing.assert_close(student.base.action_scale, hand._scale.reshape(-1)[-22:])
    torch.testing.assert_close(student.base.action_offset, hand._offset.reshape(-1)[-22:])
    reset = ResetRuntime(env, wrapped, rows, settings, args.seed, False, args.output,
                         approach_lift_m=.08 if mode == "precontact" else 0.)
    reset.episode = args.round - 1
    env.common_step_counter = args.common_step_offset
    groups, remaining = reset.reset()
    form_steps, switches = schedule(rows)
    switch = torch.tensor(switches, device=device)
    if cmd.valid_steps.tolist() != [r["reference_control_steps"] for r in rows]:
        raise ValueError("Reference control grid differs from prepared timing")
    goal = torch.tensor([r["desired_q"] for r in rows], device=device, dtype=torch.float32)
    finger_mask = sample_finger_mask(len(rows), args.seed + 1000 * args.round, device)
    if args.arm in ("s4_temporal_joint",):
        finger_mask[:] = 1.
    static = (torch.rand(len(rows), generator=torch.Generator().manual_seed(args.seed + 2000 * args.round))
              < .25).to(device) if "temporal" in args.arm else None
    open_action = ((reset.open_q - hand._offset) / hand._scale).clamp(-1, 1)
    frame = grasp_observation(tactile_actor_state(env).clone(), 107)
    history = frame[:, None].expand(-1, 8, -1).clone()
    duration = remaining + form_steps + 30
    steps = int(duration.max())
    samples = []
    contact_trace = []
    for tick in range(steps):
        cmd.clock_paused = tick < form_steps
        with torch.no_grad():
            label = teacher(groups).clamp(-1, 1)
            temporal = temporal_reference(cmd) if "temporal" in args.arm else None
            if temporal is not None:
                temporal = torch.where(static[:, None, None], goal[:, None].expand(-1, 4, -1), temporal)
            prediction = student(history, goal, finger_mask, temporal).clamp(-1, 1)
            mixed = args.beta * label + (1 - args.beta) * prediction
            active = (tick >= switch) & (tick < duration)
            if active.any():
                cpu = lambda value: value[active].detach().cpu().numpy().copy()
                item = dict(history=cpu(history), goal_q=cpu(goal), finger_mask=cpu(finger_mask),
                            teacher_action=cpu(label),
                            student_action=cpu(prediction), applied_action=cpu(mixed))
                if temporal is not None:
                    item["temporal_q"] = cpu(temporal)
                    item["temporal_static"] = cpu(static)
                samples.append(item)
            action = torch.where((tick < switch)[:, None], open_action, mixed).clamp(-1, 1)
            reference_index = cmd.time_step.clone() if args.record_contact_trace else None
            groups, _, done, _ = wrapped.step(action)
            if done.any():
                raise RuntimeError("Unexpected automatic reset")
            if args.record_contact_trace:
                force, point, observed = measure_contact_points(env, robot, env.v1_palm_id)
                contact_trace.append(dict(reference_index=reference_index.cpu().numpy().copy(),
                    force_n=force.cpu().numpy().copy(), contact_pos_palm_m=point.cpu().numpy().copy(),
                    contact_valid=observed.cpu().numpy().copy()))
            next_frame = grasp_observation(tactile_actor_state(env).clone(), 107)
            next_frame[:, 44:66] = action
            history = torch.cat((history[:, 1:], next_frame[:, None]), 1)
        if tick % 120 == 0:
            print(json.dumps(dict(tick=tick, steps=steps, samples=sum(len(x["history"]) for x in samples))), flush=True)
    if not samples:
        raise RuntimeError("No student-control states were collected")
    collected = {key: np.concatenate([part[key] for part in samples], axis=0) for key in samples[0]}
    if not np.isfinite(collected["teacher_action"]).all():
        raise ValueError("Nonfinite teacher action")
    np.savez_compressed(args.output / "online_samples.npz", **collected)
    if args.record_contact_trace:
        traces = {key: np.stack([part[key] for part in contact_trace]) for key in contact_trace[0]}
        np.savez_compressed(args.output / "contact_teacher_trace.npz", **traces)
    metadata = dict(arm=args.arm, round=args.round, beta=args.beta, mode=mode,
                    references=len(rows), samples=len(collected["history"]),
                    common_step_offset=args.common_step_offset,
                    next_common_step_offset=int(env.common_step_counter),
                    checkpoint=str(args.checkpoint), output=str(args.output / "online_samples.npz"))
    (args.output / "complete.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)
finally:
    if env is not None:
        env.close()
    app.app.close()
