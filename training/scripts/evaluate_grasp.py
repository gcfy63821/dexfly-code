"""Evaluate a frozen DexFly teacher from pregrasp through a five-second hold.

Each manifest contains one homogeneous group of precontact or legacy references.
Run the six size/mode groups separately to cover the fixed 31-object panel.
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

from isaaclab.app import AppLauncher
from dexfly_training.checkpoint_io import teacher_agent, teacher_settings

from dexfly_training.evaluation_inputs import schedule

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--robot-usd", type=Path)
parser.add_argument("--scale", type=float, required=True)
parser.add_argument("--payload-grams", type=int, nargs="+", required=True)
parser.add_argument("--evaluation-seed", type=int, default=1001)
parser.add_argument("--approach-lift-m", type=float, default=0.08)
parser.add_argument("--timing-audit", action="store_true")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)
args = parser.parse_args()

rows = json.loads(args.manifest.read_text())
if not isinstance(rows, list) or not rows:
    parser.error("Manifest must contain at least one task")
if len({row["task_id"] for row in rows}) != len(rows):
    parser.error("Task IDs must be unique within one manifest")
if not all("pregrasp_q" in row for row in rows):
    parser.error("Each task needs the recorded pregrasp_q")
if any(grams <= 0 for grams in args.payload_grams):
    parser.error("Payload masses must be positive")
if args.approach_lift_m < 0:
    parser.error("Approach lift must be nonnegative")
form_steps, finger_switch_values = schedule(rows)
wrist_switch_values = list(finger_switch_values)
if args.timing_audit:
    finger_switch_values = [
        value + row["timing_offset_frames"]
        for value, row in zip(finger_switch_values, rows)
    ]
if min(finger_switch_values) < 0:
    parser.error("Finger takeover time cannot be negative")

args.output.mkdir(parents=True, exist_ok=True)
references = args.output / "references.json"
references.write_text(json.dumps([row["reference"] for row in rows], indent=2) + "\n")
os.environ.update(
    SHARPA_N_EPISODES=str(len(rows)),
    SHARPA_MIXED_REFERENCE_FILE=str(references),
    SHARPA_SEQUENCE_FILE=str(references),
    SHARPA_WRIST_RANDOM="0",
)
settings = teacher_settings(args.checkpoint)
if args.robot_usd:
    settings["robot_usd"] = str(args.robot_usd.resolve())
stage = dict(settings["stage"])
stage.pop("button_teacher", None)
stage.update(
    control_dr=False,
    control_dr_profile=None,
    action_delay_max_steps=0,
    real_hand_joint_limits=True,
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
    schedule_ratios=[1.0, 0.0, 0.0],
    grasp_library=None,
    wrist_offset={"probability": 0.0},
    support_surface=True,
    disable_hand_plate_collision=False,
)
for key in ("object_pose_dr", "object_mass_dr_kg", "dexcanvas_mass_dr_kg"):
    stage.pop(key, None)
    settings.pop(key, None)
settings["stage"] = stage
(args.output / "recipe.json").write_text(
    json.dumps(
        {
            "checkpoint": str(args.checkpoint),
            "manifest": str(args.manifest),
            "robot_usd": settings["robot_usd"],
            "scale": args.scale,
            "payload_grams": args.payload_grams,
            "evaluation_seed": args.evaluation_seed,
            "approach_lift_m": args.approach_lift_m,
            "timing_audit": args.timing_audit,
            "initial_pose": "recorded Dexonomy pregrasp",
            "form_steps": form_steps,
            "rollout_mode": rows[0]["rollout_mode"],
            "hold_steps": 150,
            "stage": stage,
        },
        indent=2,
    )
    + "\n"
)

app = AppLauncher(args)
# This command is one simulator process. Headless Kit has blocked during
# app.close() after writing results in headless mode; process exit cleans up.
import gymnasium as gym
import numpy as np
import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import parse_env_cfg

import dexfly_training.hoi.tasks  # noqa: F401 - register simulation tasks
from dexfly_training.hoi.interaction.command_ablation_metrics import score_episode
from dexfly_training.hoi.control.environment import (
    _contact,
    _object_contact_by_finger,
)
from dexfly_training.hoi.control.tracking_environment import configure_tracking
from dexfly_training.hoi.control.tracking_policy import TrackingOnPolicyRunner
from dexfly_training.hoi.tasks.manager_based.sharpa_hand_local.contact_teacher import (
    configure_contact_teacher,
)
from dexfly_training.runtime import ResetRuntime

torch.set_num_threads(1)
torch.manual_seed(args.evaluation_seed)
np.random.seed(args.evaluation_seed)
cfg = parse_env_cfg("Sharpa-Hand-Local-v0", device=args.device, num_envs=len(rows))
cfg.seed = args.evaluation_seed
configure_contact_teacher(cfg, None, settings["robot_usd"], settings, physical_reset=True)
configure_tracking(cfg, stage, args.output / "patterns")
cfg.commands.reference.random_start = False
for name in ("reference_done", "time_out", "dropped"):
    if hasattr(cfg.terminations, name):
        setattr(cfg.terminations, name, None)
env = gym.make("Sharpa-Hand-Local-v0", cfg=cfg).unwrapped
wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
cmd = env.command_manager.get_term("reference")
robot = cmd.robot
hand = env.action_manager.get_term("hand")
robot.write_joint_limits_to_sim(
    torch.tensor([[[-314.159, 314.159]] * 3], device=env.device)
    .expand(len(rows), -1, -1)
    .contiguous(),
    joint_ids=cmd.wrist_ids[3:],
)
agent = teacher_agent(args.checkpoint)
runner = TrackingOnPolicyRunner(wrapped, agent, log_dir=None, device=env.device)
runner.load(str(args.checkpoint), load_optimizer=False)
runner.alg.policy.requires_grad_(False)
runner.alg.policy.eval()
teacher = runner.get_inference_policy(device=env.device)
reset = ResetRuntime(
    env, wrapped, rows, settings, args.evaluation_seed, False, args.output
)

# Apply the same smoothly decaying 8 cm wrist clearance used by the fixed panel.
original_update = cmd._update_command
wrist_switch = torch.tensor(wrist_switch_values, device=env.device)
tick = 0

def update_wrist():
    original_update()
    if args.approach_lift_m:
        fraction = ((tick + 1) / wrist_switch.clamp_min(1).float()).clamp(0, 1)
        smooth = fraction.square() * (3 - 2 * fraction)
        target = robot.data.joint_pos_target[:, cmd.wrist_ids].clone()
        target[:, 2] += args.approach_lift_m * (1 - smooth)
        robot.set_joint_position_target(target, joint_ids=cmd.wrist_ids)

cmd._update_command = update_wrist
mass_view = cmd.object.root_physx_view
original_mass = mass_view.get_masses().clone()
original_inertia = mass_view.get_inertias().clone()
mass_ids = torch.arange(len(rows), device=original_mass.device, dtype=torch.int32)
finger_switch = torch.tensor(finger_switch_values, device=env.device)
dt = float(env.step_dt)
if abs(dt - 1 / 30) > 1e-6:
    raise ValueError(f"Expected 30 Hz policy control, got {1 / dt:g} Hz")

def capture():
    object_data = env.scene["object"].data
    contact = _object_contact_by_finger(env)
    if contact.ndim == 3:
        contact = contact.norm(dim=-1)
    cpu = lambda value: value.detach().cpu().numpy().copy()
    return {
        "object_pose": cpu(
            torch.cat(
                (object_data.root_pos_w - env.scene.env_origins, object_data.root_quat_w),
                dim=-1,
            )
        ),
        "hand_q": cpu(robot.data.joint_pos[:, cmd.hand_ids]),
        "wrist_q": cpu(robot.data.joint_pos[:, cmd.wrist_ids]),
        "finger_targets": cpu(robot.data.joint_pos_target[:, cmd.hand_ids]),
        "object_contact_N": cpu(contact),
        "tip_force_N": cpu(_contact(env)),
    }

for grams in args.payload_grams:
    folder = args.output / f"{grams}g"
    if (folder / "episodes.json").is_file():
        print(f"Skipping completed mass {grams} g", flush=True)
        continue
    folder.mkdir(parents=True, exist_ok=True)
    started = time.time()
    torch.manual_seed(args.evaluation_seed)
    np.random.seed(args.evaluation_seed)
    reset.episode = 0
    env.common_step_counter = 0
    groups, remaining = reset.reset()
    requested = reset.open_q.new_tensor([row["pregrasp_q"] for row in rows])
    bounds = env.v1_real_hand_bounds
    lower = torch.maximum(bounds[:, 0], hand._offset - hand._scale)
    upper = torch.minimum(bounds[:, 1], hand._offset + hand._scale)
    reset.open_q = requested.clamp(lower, upper)
    robot.write_joint_state_to_sim(
        reset.open_q, torch.zeros_like(reset.open_q), joint_ids=cmd.hand_ids
    )
    robot.set_joint_position_target(reset.open_q, joint_ids=cmd.hand_ids)
    env.action_manager.reset()
    if args.approach_lift_m:
        wrist = robot.data.joint_pos[:, cmd.wrist_ids].clone()
        wrist[:, 2] += args.approach_lift_m
        robot.write_joint_state_to_sim(
            wrist, torch.zeros_like(wrist), joint_ids=cmd.wrist_ids
        )
        robot.set_joint_position_target(wrist, joint_ids=cmd.wrist_ids)
    env.sim.forward()
    env.scene.update(env.physics_dt)
    env.observation_manager.reset()
    groups = wrapped.get_observations()
    mass = torch.full_like(original_mass, grams / 1000)
    inertia = original_inertia * (mass / original_mass).reshape(len(rows), 1)
    mass_view.set_masses(mass, mass_ids)
    mass_view.set_inertias(inertia, mass_ids)
    torch.testing.assert_close(mass_view.get_masses(), mass)
    inertia_error = (
        (mass_view.get_inertias() - inertia).norm(dim=-1)
        / inertia.norm(dim=-1)
    )
    if not torch.isfinite(inertia_error).all() or inertia_error.max() > 1e-4:
        raise ValueError(f"Unexpected PhysX inertia error: {inertia_error.max().item()}")
    lengths = remaining + form_steps + 150
    horizon = int(lengths.max())
    open_action = ((reset.open_q - hand._offset) / hand._scale).clamp(-1, 1)
    streams = [capture()]
    with torch.no_grad():
        for tick in range(horizon):
            cmd.clock_paused = tick < form_steps
            action = teacher(groups).clamp(-1, 1)
            action = torch.where((tick < finger_switch)[:, None], open_action, action)
            if not torch.isfinite(action).all():
                raise RuntimeError("Nonfinite teacher action")
            groups, _, done, _ = wrapped.step(action)
            if done.any():
                raise RuntimeError("Unexpected evaluation reset")
            streams.append(capture())
            if tick % 120 == 0:
                print(f"{grams} g: step {tick}/{horizon}", flush=True)
    torch.testing.assert_close(cmd.time_step, cmd.valid_steps[cmd.env_episode] - 1)
    if not bool((cmd.held_steps >= 150).all()):
        raise RuntimeError("Five-second hold was incomplete")
    arrays = {key: np.stack([frame[key] for frame in streams]) for key in streams[0]}
    episodes = []
    for index, row in enumerate(rows):
        count = int(lengths[index])
        one = {key: value[: count + 1, index] for key, value in arrays.items()}
        data = {key: value[1:] for key, value in one.items()}
        data["initial_z"] = float(one["object_pose"][0, 2])
        score = score_episode(
            data, dt, form_steps + int(remaining[index]), count
        )
        reference_end = form_steps + int(remaining[index])
        reference_z = (
            one["object_pose"][: reference_end + 1, 2]
            - one["object_pose"][0, 2]
        )
        reference_contact = (
            one["object_contact_N"][: reference_end + 1] > 0.5
        ).sum(axis=-1) >= 2
        score["sustained_lift_success"] = score["lift_success"]
        score["lift_success"] = bool(
            score["finite"] and ((reference_z >= 0.03) & reference_contact).any()
        )
        score["reference_max_lift_m"] = float(reference_z.max())
        episodes.append(
            {
                "task_id": row["task_id"],
                "key": row["key"],
                "object_id": row["object_id"],
                "panel": row["panel"],
                "rollout_mode": row["rollout_mode"],
                "scale": args.scale,
                "mass_g": grams,
                "seed": args.evaluation_seed,
                "checkpoint": str(args.checkpoint),
                "frames": count,
                "switch_frame": int(finger_switch[index]),
                "reference_frames": int(remaining[index]),
                **score,
            }
        )
    np.savez_compressed(
        folder / "trajectories.npz",
        **arrays,
        keys=np.array([row["key"] for row in rows]),
        time_step_s=np.array(dt),
        actual_mass_kg=mass_view.get_masses().cpu().numpy(),
    )
    (folder / "episodes.json").write_text(json.dumps(episodes, indent=2) + "\n")
    print(
        f"{grams} g: lift {sum(row['lift_success'] for row in episodes)}/{len(episodes)}, "
        f"sustained lift {sum(row['sustained_lift_success'] for row in episodes)}/{len(episodes)}, "
        f"HOLD5 {sum(row['hold_5s_success'] for row in episodes)}/{len(episodes)} "
        f"in {time.time() - started:.1f} s",
        flush=True,
    )

combined = []
for grams in args.payload_grams:
    combined.extend(json.loads((args.output / f"{grams}g/episodes.json").read_text()))
with (args.output / "per_episode.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(combined[0]))
    writer.writeheader()
    writer.writerows(combined)
summary = [
    {
        "scale": args.scale,
        "mass_g": grams,
        "lift_successes": sum(
            row["lift_success"] for row in combined if row["mass_g"] == grams
        ),
        "sustained_lift_successes": sum(
            row["sustained_lift_success"] for row in combined if row["mass_g"] == grams
        ),
        "hold5_successes": sum(
            row["hold_5s_success"] for row in combined if row["mass_g"] == grams
        ),
        "tasks": len(rows),
    }
    for grams in args.payload_grams
]
with (args.output / "summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
