"""Measured finger posture captured once per handoff, not a desired grasp pose."""

import torch


class HandoffQContext:
    def __init__(self, scale, offset):
        self.scale = scale.detach().clone()
        self.offset = offset.detach().clone()
        self.q = None

    def reset(self, measured_q):
        if measured_q.shape[-1] != 22 or not torch.isfinite(measured_q).all():
            raise ValueError("Expected finite measured 22-joint handoff posture")
        self.q = measured_q.detach().clone()

    def append(self, feedback):
        if self.q is None:
            raise RuntimeError("Capture the actual handoff posture first")
        if feedback.shape[-1] != 107 or feedback.shape[:-1] != self.q.shape[:-1]:
            raise ValueError("Expected aligned 107D feedback and handoff q")
        # Same units as the deployed joint interface; retain measured deviations,
        # rather than silently clipping measurements to the action range.
        return torch.cat((feedback, (self.q - self.offset) / self.scale.clamp_min(1e-6)), -1)
