"""Resample joint commands with an explicit full terminal hold window."""

import numpy as np


def resample_motion(times, joint_positions, control_dt, hold_s):
    times = np.asarray(times, dtype=np.float64)
    q = np.asarray(joint_positions, dtype=np.float32)
    if times.ndim != 1 or q.shape != (len(times), 22) or len(times) < 2:
        raise ValueError("motion requires at least two timed 22-joint samples")
    if (
        not np.isfinite(times).all()
        or not np.isfinite(q).all()
        or times[0] != 0
        or not np.all(np.diff(times) > 0)
    ):
        raise ValueError("motion times must start at zero and strictly increase")
    if not np.isfinite(control_dt) or control_dt <= 0 or not np.isfinite(hold_s) or hold_s <= 0:
        raise ValueError("control dt and hold duration must be positive")
    motion_steps = int(np.ceil(times[-1] / control_dt - 1e-10))
    hold_steps = int(np.ceil(hold_s / control_dt - 1e-10))
    # The extra final sample is observation-only: actions execute indices
    # [0, motion_steps + hold_steps), then the environment terminates.
    sample_times = np.arange(motion_steps + hold_steps + 1) * control_dt
    motion = np.stack([np.interp(sample_times, times, q[:, j]) for j in range(22)], axis=-1)
    return motion, motion_steps, hold_steps
