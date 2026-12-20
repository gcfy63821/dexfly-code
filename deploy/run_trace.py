"""Replay a measured hand-feedback trace through the button/grasp interface.

This runs inference only. Recorded feedback does not react to the new actions,
so the output is an interface check, not a physical success evaluation.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dexfly_interface.button_grasp import ButtonGraspInterface, ReferenceGrasp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--feedback", type=Path, required=True,
                   help="NPZ with local_frame [T,107] and optional button [T]")
    p.add_argument("--joint-limits", type=Path, required=True,
                   help="NPZ with lower and upper hand joint limits [22] in radians")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--opening-fraction", type=float, default=.5)
    p.add_argument("--max-steps", type=int)
    args = p.parse_args()
    if args.output.exists():
        p.error(f"Output exists: {args.output}")
    reference = ReferenceGrasp(args.reference)
    with np.load(args.feedback, allow_pickle=False) as data:
        frames = data["local_frame"].astype(np.float32)
        button = data["button"].astype(bool) if "button" in data.files else None
    with np.load(args.joint_limits, allow_pickle=False) as data:
        limits = np.stack((data["lower"], data["upper"]), axis=-1)
    if frames.ndim != 2 or frames.shape[1] != 107 or not np.isfinite(frames).all():
        raise ValueError("Feedback needs finite [T,107] local frames")
    count = min(len(frames), len(reference.q), args.max_steps or len(frames))
    if button is None:
        button = np.arange(count) >= reference.takeover_index
    elif len(button) < count:
        raise ValueError("Button trace shorter than feedback")
    joint_names = json.loads((Path(__file__).resolve().parents[1] /
                              "src/dexfly_interface/teacher_settings.json").read_text())["joint_names"]
    pregrasp = reference.make_pregrasp(joint_names, limits, args.opening_fraction)
    controller = ButtonGraspInterface(args.checkpoint, pregrasp, reference.goal_q)
    controller.reset()
    actions = np.stack([controller.step(frames[i], bool(button[i])) for i in range(count)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, hand_target_rad=actions,
                        wrist_position_m=reference.position[:count],
                        wrist_quaternion_wxyz=reference.quaternion[:count],
                        button=button[:count], pregrasp_q_rad=pregrasp,
                        goal_q_rad=reference.goal_q)
    print(args.output)


if __name__ == "__main__":
    main()
