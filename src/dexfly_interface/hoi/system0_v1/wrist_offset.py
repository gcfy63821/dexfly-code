"""Smooth per-episode actuator offsets; reference and object goals stay unchanged."""

import torch


def sample_wrist_offset(count, translation_m, rotation_rad, scale, probability, *, device):
    bounds = torch.tensor([*translation_m, *rotation_rad], device=device)
    offset = (2 * torch.rand(count, 6, device=device) - 1) * bounds * scale
    return offset * (torch.rand(count, 1, device=device) < probability)


def apply_wrist_offset(target, offset, age_steps, ramp_steps):
    """Scene-axis xyz metres + intrinsic XYZ joint-angle radians, not a rotvec.

    Reset uses the nominal reference state. The actuator bias ramps smoothly
    from zero, so no displaced physical state is teleported into the object.
    """
    fraction = (age_steps.float() / max(1, ramp_steps)).clamp(0, 1)
    fraction = fraction.square() * (3 - 2 * fraction)
    return target + fraction[..., None] * offset
