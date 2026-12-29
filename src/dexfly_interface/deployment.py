"""Measured handoff and position targets for the right-hand joint-prompt policy."""

import time
from collections import deque

import numpy as np

from .inference import StudentRuntime
from .sharpa import (
    JOINT_NAMES,
    REAL_LIMITS,
    HandSample,
    TipFrameFK,
    real_hand_frame,
    sharpa_sdk_f6_to_policy,
)


class GraspDeployment:
    """One right hand. The host owns sampling, release, and all actuator writes."""

    period = 1 / 30
    joint_names = JOINT_NAMES

    def __init__(self, checkpoint, *, device="cpu", urdf=None):
        self.student = StudentRuntime(checkpoint, device=device)
        m = self.student.metadata
        if (
            tuple(m["joint_names"]) != self.joint_names
            or m.get("architecture")
            or m.get("context_mode") != "desired_q"
            or m["frame_width"] != 129
            or m["history_length"] != 8
            or not np.isclose(m["control_period_s"], self.period)
        ):
            raise ValueError("Expected the right-hand 30 Hz joint-prompt GRU")
        self.scale = self.student.scale.cpu().numpy()
        self.offset = self.student.offset.cpu().numpy()
        self.alpha = float(m["action_smoothing_alpha"])
        if (
            any(
                a.shape != (22,) or not np.isfinite(a).all()
                for a in (self.scale, self.offset)
            )
            or (self.scale <= 0).any()
            or not 0 < self.alpha <= 1
        ):
            raise ValueError("Invalid checkpoint action mapping")
        self.fk = TipFrameFK(urdf)
        self.reset()

    def reset(self):
        self.history = deque(maxlen=8)
        self.previous_action = np.zeros(22, np.float32)
        self.previous_target = self.goal = None
        self.ticks = 0
        self.mode = "idle"
        self.last_time = None

    def _frame(self, sample, now):
        times = np.asarray(sample.tactile_time_s, float)
        if times.shape != (5,) or not np.all((0 <= now - times) & (now - times <= 1)):
            raise ValueError("Expected five fresh tactile timestamps")
        for stamp in (sample.hand_time_s, sample.wrist_time_s):
            if not 0 <= now - stamp <= 0.25:
                raise ValueError("Stale or future hand/wrist sample")
        if self.last_time is not None and sample.hand_time_s <= self.last_time:
            raise ValueError("Hand timestamps must advance")
        frame = real_hand_frame(
            sample.q_rad,
            sample.dq_rad_s,
            sample.palm_twist,
            sharpa_sdk_f6_to_policy(sample.sdk_f6_xyz_N),
            self.fk.rotations(sample.q_rad),
            np.ones(5, bool),
        )
        frame[44:66] = self.previous_action
        return frame

    def _advance(self, sample, now, pre_action=None):
        frame = self._frame(sample, now)
        if self.mode == "hold":
            target = self.previous_target.copy()
            raw = ((target - self.offset) / self.scale).clip(-1, 1)
        else:
            raw = pre_action
            if raw is None:
                history = np.stack([*list(self.history)[1:], frame])
                raw = self.student.infer_history(history, goal_q=self.goal)
            nominal = self.offset + self.scale * raw
            previous = (
                frame[:22] if self.previous_target is None else self.previous_target
            )
            target = self.alpha * nominal + (1 - self.alpha) * previous
            target = target.clip(REAL_LIMITS[:, 0], REAL_LIMITS[:, 1]).astype(
                np.float32
            )
        if not np.isfinite(target).all() or np.max(np.abs(target - frame[:22])) > 1.5:
            raise ValueError("Invalid target or measured joint deviation above 1.5 rad")
        self.history.append(frame)
        self.last_time = sample.hand_time_s
        self.previous_action = raw.copy()
        self.previous_target = target.copy()
        return target

    def start(self, *, goal_q, pregrasp_q, history, now_s=None):
        """On press, replay eight (HandSample, capture_time_s) pairs without sending targets."""
        self.reset()
        now = time.monotonic() if now_s is None else float(now_s)
        self.goal = np.array(goal_q, np.float32, copy=True)
        pre = np.asarray(pregrasp_q, np.float32)
        if any(q.shape != (22,) or not np.isfinite(q).all() for q in (pre, self.goal)):
            raise ValueError("Expected two finite 22D poses in radians")
        lower = np.maximum(REAL_LIMITS[:, 0], self.offset - self.scale)
        upper = np.minimum(REAL_LIMITS[:, 1], self.offset + self.scale)
        if ((pre < lower - 1e-5) | (pre > upper + 1e-5)).any():
            raise ValueError("Pregrasp outside hand or action limits")
        stamps = [s.hand_time_s for s, _ in history]
        if (
            len(stamps) != 8
            or not np.all(np.diff(stamps) <= 0.1)
            or not 0 <= now - stamps[-1] <= 0.25
        ):
            raise ValueError("Expected eight recent pregrasp frames at 30 Hz")
        pre_action = ((pre - self.offset) / self.scale).clip(-1, 1)
        for sample, captured in history:
            if not sample.hand_time_s <= captured <= now:
                raise ValueError("Invalid pregrasp capture time")
            self._advance(sample, captured, pre_action)
        self.mode = "policy"

    def step(self, sample: HandSample, *, now_s=None):
        """Return one absolute position target in radians, including smoothing and limits."""
        if self.mode == "idle":
            raise RuntimeError(
                "Call start with measured pregrasp history on button press"
            )
        target = self._advance(
            sample, time.monotonic() if now_s is None else float(now_s)
        )
        if self.mode == "policy":
            self.ticks += 1
            if self.ticks == 30:
                self.mode = "hold"
        return target
