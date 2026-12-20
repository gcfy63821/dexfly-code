"""Causal command differences, with repeated reads and per-environment resets."""

import math

import torch


class FingertipCommandHistory:
    def __init__(self, control_dt):
        if not math.isfinite(control_dt) or control_dt <= 0:
            raise ValueError("control dt must be finite and positive")
        self.control_dt = control_dt
        self.step = None
        self.current = self.previous = self.valid_previous = self.initialized = None

    def reset(self, indices=None):
        if self.initialized is not None:
            selected = slice(None) if indices is None else indices
            self.initialized[selected] = False
            self.valid_previous[selected] = False

    def velocity(self, target, step):
        if target.ndim != 3 or target.shape[1:] != (5, 3) or not torch.isfinite(target).all():
            raise ValueError("finite batched five-fingertip targets required")
        if self.current is None:
            self.current = target.clone()
            self.previous = target.clone()
            self.initialized = torch.zeros(len(target), device=target.device, dtype=torch.bool)
            self.valid_previous = self.initialized.clone()
        if target.shape != self.current.shape or target.device != self.current.device:
            raise ValueError("command history batch shape and device must remain unchanged")
        if self.step is not None and step < self.step:
            raise ValueError("control step must be monotonic")
        if step != self.step:
            self.previous.copy_(self.current)
            self.valid_previous.copy_(self.initialized)
            self.step = step
        self.current.copy_(target)
        result = (target - self.previous) / self.control_dt
        result = torch.where(self.valid_previous[:, None, None], result, 0.0)
        self.initialized.fill_(True)
        return result


class FingertipVelocityHistory(FingertipCommandHistory):
    """Difference measured tip velocity across completed control steps."""

    def acceleration(self, measured_velocity, step):
        return self.velocity(measured_velocity, step)
