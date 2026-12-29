"""Replay a single right-hand grasp without device access."""

import argparse
from pathlib import Path

import numpy as np
import torch

from dexfly_interface.agent_harness import PoseBank
from dexfly_interface.deployment import GraspDeployment
from dexfly_interface.sharpa import HandSample


def synthetic(pre):
    for i in range(43):
        t = i / 30
        yield (
            HandSample(
                np.asarray(pre),
                np.zeros(22),
                np.zeros(6),
                np.zeros((5, 3)),
                t,
                np.full(5, t),
                t,
            ),
            t,
        )


def measured(path):
    with np.load(path, allow_pickle=False) as data:
        for i, now in enumerate(data["observed_s"]):
            yield (
                HandSample(**{key: data[key][i] for key in HandSample.__annotations__}),
                now,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="checkpoints/joint_prompt/seed42/student.pt"
    )
    parser.add_argument("--grasp", type=int, default=1)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy = GraspDeployment(args.checkpoint)
    pose = PoseBank(joint_names=policy.joint_names).preview(args.grasp)
    pre = pose.pregrasp_q_rad
    rows = list(measured(args.trace) if args.trace else synthetic(pre))
    if len(rows) < 9:
        raise ValueError("Provide eight pregrasp frames and at least one policy frame")
    policy.start(
        goal_q=pose.prompt["q"], pregrasp_q=pre, history=rows[:8], now_s=rows[8][1]
    )
    targets, feedback = [], []
    for sample, now in rows[8:]:
        targets.append(policy.step(sample, now_s=now))
        feedback.append(policy.history[-1])
    print(
        pose.name,
        "policy steps",
        policy.ticks,
        "hold steps",
        len(targets) - policy.ticks,
    )
    if args.output:
        np.savez(args.output, target_q_rad=targets, local_frame=feedback)


if __name__ == "__main__":
    main()
