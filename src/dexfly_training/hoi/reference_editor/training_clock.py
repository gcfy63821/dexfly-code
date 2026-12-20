"""Vectorized, causal source-frame clock for paused teacher references.

The clock has no simulator dependency. Return/release needs measured table
support, so it is deliberately not encoded as a fixed-time source index here.
"""

from dataclasses import dataclass

import torch

ORIGINAL = 0
ALWAYS_ZERO = 1
DELAYED_HOLD = 2
RETURN_RELEASE = 3


@dataclass
class ClockState:
    mode: torch.Tensor
    close: torch.Tensor
    length: torch.Tensor
    delay: torch.Tensor
    hold: torch.Tensor
    elapsed: torch.Tensor

    def __post_init__(self):
        values = (self.mode, self.close, self.length, self.delay, self.hold, self.elapsed)
        if any(v.ndim != 1 or v.shape != self.mode.shape for v in values):
            raise ValueError("Clock fields must be one vector per environment")
        if torch.any(self.close < 1) or torch.any(self.close >= self.length):
            raise ValueError("Pause frame must precede the final source frame")

    @property
    def pause(self) -> torch.Tensor:
        return self.close - 1

    def switched(self) -> torch.Tensor:
        """Whether button 1 has already occurred at the current observation."""
        active = (self.mode == DELAYED_HOLD) | (self.mode == RETURN_RELEASE)
        return active & (self.elapsed >= self.pause + self.delay)

    def source_indices(self, future_offsets: torch.Tensor) -> torch.Tensor:
        """Map current/future observation slots without showing an unseen flip.

        `future_offsets` is a one-dimensional vector of control-step offsets.
        Before the actual flip, even future slots beyond its sampled time remain
        at the paused reference frame.
        """
        if future_offsets.ndim != 1:
            raise ValueError("Expected a vector of future control-step offsets")
        t = self.elapsed[:, None] + future_offsets[None, :]
        original = t.minimum(self.length[:, None] - 1)
        pause = self.pause[:, None]
        zero = t.minimum(pause)
        switch = pause + self.delay[:, None]
        resumed = (pause + (t - switch).clamp_min(0)).minimum(self.length[:, None] - 1)
        delayed = torch.where(self.switched()[:, None], resumed, zero)
        return torch.where(
            (self.mode == ORIGINAL)[:, None],
            original,
            torch.where((self.mode == ALWAYS_ZERO)[:, None], zero, delayed),
        )

    def final_step(self) -> torch.Tensor:
        """Reference end including terminal hold; excludes return/release mode."""
        nominal = self.length - 1 + self.hold
        delayed = self.length - 1 + self.delay + self.hold
        return torch.where(self.mode == DELAYED_HOLD, delayed, nominal)

    def done(self) -> torch.Tensor:
        return (self.mode != RETURN_RELEASE) & (self.elapsed >= self.final_step())

    def advance(self) -> None:
        self.elapsed += 1
