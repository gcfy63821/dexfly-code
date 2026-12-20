"""Horizontal object-reset augmentation, with an unchanged-position mixture."""

import math

import torch


def planar_object_reset_offsets(count, amplitude, probability, device):
    if not math.isfinite(amplitude) or amplitude < 0 or not 0 <= probability <= 1:
        raise ValueError("reset amplitude must be finite/nonnegative and probability in [0,1]")
    if amplitude == 0:
        return torch.zeros(count, 3, device=device)
    # Keep the original three-coordinate draw at probability 1, including RNG consumption.
    offsets = (torch.rand(count, 3, device=device) * 2 - 1) * amplitude
    offsets[:, 2] = 0
    if probability < 1:
        offsets *= (torch.rand(count, device=device) < probability)[:, None]
    return offsets
