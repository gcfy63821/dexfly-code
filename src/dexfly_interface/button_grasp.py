"""Pregrasp → button takeover → student grasp, with an external wrist reference."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .inference import StudentRuntime, unified_joint_packet


@dataclass(frozen=True)
class WristReference:
    position_m: np.ndarray
    quaternion_wxyz: np.ndarray


class ReferenceGrasp:
    """Read a Dexonomy pure-hand reference without simulator dependencies."""

    def __init__(self, reference: str | Path):
        with np.load(reference, allow_pickle=False) as data:
            self.q = data["joint_pos"].astype(np.float32)
            self.position = data["root_pos_w"].astype(np.float32)
            self.quaternion = data["root_quat_wxyz"].astype(np.float32)
            self.phase = data["phase"].astype(str)
            self.time = data["timestamps_s"].astype(np.float64)
        if self.q.ndim != 2 or self.q.shape[1] != 22 or len(self.position) != len(self.q):
            raise ValueError("Invalid pure-hand reference")
        closing = np.flatnonzero(self.phase == "CLOSE")
        if not len(closing):
            raise ValueError("Reference has no CLOSE phase")
        self.takeover_index = max(0, int(closing[0]) - 5)
        self.anchor_q = self.q[max(0, int(closing[0]) - 1)].copy()
        self.goal_q = self.q[int(closing[-1])].copy()

    def make_pregrasp(self, joint_names, joint_limits_rad, opening_fraction=0.5):
        """Apply the source-aware opening rule used at simulator reset."""
        from .pregrasp import open_from_anchor
        bounds = np.asarray(joint_limits_rad, dtype=np.float32)
        if len(joint_names) != 22 or bounds.shape != (22, 2):
            raise ValueError("Expected 22 joint names and [22,2] physical limits")
        return open_from_anchor(self.anchor_q, joint_names, bounds, opening_fraction).astype(np.float32)

    def wrist(self, index: int) -> WristReference:
        i = min(max(int(index), 0), len(self.q) - 1)
        return WristReference(self.position[i].copy(), self.quaternion[i].copy())


class ButtonGraspInterface:
    """Single-trial finger controller; call ``reset`` for every new trial.

    Button 0 commands the given pregrasp pose. Button 1 lets the frozen student
    command fingers. The wrist remains the caller's reference at every step.
    The caller supplies the same calibrated 107D local feedback used in training.
    The simulator's own action smoothing and limits should be used once, after
    this output; this class returns unsmoothed absolute joint targets in radians.
    """

    def __init__(self, checkpoint, pregrasp_q, goal_q, *, finger_mask=None, device="cpu"):
        self.student = StudentRuntime(checkpoint, device=device)
        self.pregrasp_q = self._q(pregrasp_q)
        self.goal_q = self._q(goal_q)
        self.finger_mask = np.ones(5, dtype=np.float32) if finger_mask is None else np.asarray(finger_mask, dtype=np.float32)
        if self.finger_mask.shape != (5,) or not np.isin(self.finger_mask, (0, 1)).all() or not self.finger_mask.any():
            raise ValueError("Finger mask needs at least one valid finger")
        self.active = False

    @staticmethod
    def _q(value):
        q = np.asarray(value, dtype=np.float32)
        if q.shape != (22,) or not np.isfinite(q).all():
            raise ValueError("Expected finite 22D hand pose in radians")
        return q.copy()

    def reset(self):
        self.student.reset()
        self.active = False

    def normalize_applied_target(self, applied_q):
        """Encode the actually applied finger target for next frame's history."""
        q = self._q(applied_q)
        scale = self.student.scale.cpu().numpy()
        offset = self.student.offset.cpu().numpy()
        return np.clip((q - offset) / scale, -1, 1).astype(np.float32)

    def step(self, local_frame, button: bool, *, packet=None):
        if not button:
            if self.active:
                self.student.reset()
            self.active = False
            return self.pregrasp_q.copy()
        if not self.active:
            self.student.reset()
            self.active = True
        if self.student.arm == "combined" and packet is None:
            packet = unified_joint_packet(self.goal_q, self.finger_mask)
        return self.student.step(local_frame, goal_q=self.goal_q,
                                 finger_mask=self.finger_mask, packet=packet)
