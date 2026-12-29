"""Hand command student deployment; no Isaac Lab or object-state dependency."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dexfly_interface.sharpa import (
    REAL_LIMITS,
    HandSample,
    TipFrameFK,
    palm_twist_from_world,
)
from dexfly_training.hoi.assets import GENERATED_DIR
from dexfly_training.hoi.interaction.command_student import (
    PHASES,
    CommandRuntime,
)

__all__ = [
    "REAL_LIMITS",
    "ClusterStudentDeploy",
    "HandCommand",
    "HandSample",
    "palm_twist_from_world",
]


@dataclass(frozen=True)
class HandCommand:
    grasp_id: int
    phase: str

    def __post_init__(self):
        if not isinstance(self.grasp_id, int) or self.grasp_id < 0:
            raise ValueError("grasp_id must be a nonnegative integer")
        if self.phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}")


class ClusterStudentDeploy:
    """Build one 8-frame observation and produce one absolute 22-joint target.

    Caller controls the wrist separately. No object state enters this policy.
    `step` computes a target; it never transmits an actuator command.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str = "cpu",
        urdf: str | Path | None = None,
    ):
        self.policy = CommandRuntime(str(checkpoint), device=device)
        if self.policy.num_grasps not in (5, 6):
            raise ValueError(
                "This deploy interface expects a five- or six-command student"
            )
        self.fk = TipFrameFK(
            urdf if urdf is not None else GENERATED_DIR / "right_sharpa_floating.urdf"
        )
        self.command: HandCommand | None = None

    def set_command(self, grasp_id: int, phase: str):
        command = HandCommand(grasp_id, phase.upper())
        if command.grasp_id >= self.policy.num_grasps:
            raise ValueError(
                f"This checkpoint accepts grasp_id 0..{self.policy.num_grasps - 1}"
            )
        if self.command is None or self.command.grasp_id != command.grasp_id:
            self.policy.reset()
        self.command = command

    def reset(self):
        self.policy.reset()
        self.command = None

    def step(self, sample: HandSample, *, now_s: float | None = None) -> np.ndarray:
        if self.command is None:
            raise RuntimeError("Set a grasp command before inference")
        now = time.monotonic() if now_s is None else float(now_s)
        if (
            not np.isfinite(sample.wrist_time_s)
            or not 0 <= now - sample.wrist_time_s <= 0.25
        ):
            raise ValueError("Wrist state is stale or timestamp is in the future")
        q = np.asarray(sample.q_rad, np.float32)
        target = self.policy.step_real(
            q,
            sample.dq_rad_s,
            sample.palm_twist,
            sample.sdk_f6_xyz_N,
            self.fk.rotations(q),
            self.command.grasp_id,
            self.command.phase,
            now_s=now,
            hand_time_s=sample.hand_time_s,
            tactile_time_s=sample.tactile_time_s,
        )
        target = np.clip(target, REAL_LIMITS[:, 0], REAL_LIMITS[:, 1]).astype(
            np.float32
        )
        if np.max(np.abs(target - q)) > 1.5:
            raise ValueError("Clamped hand target exceeds 1.5 rad from measured q")
        self.policy.previous_target = target.copy()
        return target
