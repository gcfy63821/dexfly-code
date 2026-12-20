"""Shared causal L3-prime clock for tensor training and NumPy evaluation.

The caller supplies only whether a flip has happened, never a future button.
All hand, wrist and object fields must use the returned source indices.
"""

MODES = ("original", "command_timed", "state_triggered", "grasp_type_override")


def validate_mode(mode):
    if mode not in MODES:
        raise ValueError(f"Unknown reference editing mode: {mode}")
    if mode not in MODES[:2]:
        raise NotImplementedError(f"Reference editing mode {mode} is reserved, not enabled")


def source_indices(t, *, pause, end, flipped, on_frame, backend, mode="command_timed"):
    """Return source indices; arguments may be broadcast NumPy or torch arrays.

    `t` is the requested episode time, including future offsets. `flipped`
    describes the current observation, and is deliberately independent of t.
    """
    validate_mode(mode)
    nonnegative = backend.where(t < 0, 0, t)
    if mode == "original":
        return backend.minimum(nonnegative, end)
    waiting = backend.minimum(nonnegative, pause)
    since_flip = backend.where(t < on_frame, 0, t - on_frame)
    resumed = backend.minimum(pause + since_flip, end)
    return backend.where(flipped, resumed, waiting)
