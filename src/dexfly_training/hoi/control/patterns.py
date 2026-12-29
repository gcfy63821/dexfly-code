"""Episode/phase/random schedules with object-validity-conditioned sampling."""

import torch

PATTERNS = (
    "full_joint",
    "partial_joint",
    "full_tip",
    "partial_tip",
    "joint_tip",
    "object_only",
    "object_tip",
)


def masks(ids, object_available, full_reference=False):
    if bool(((ids < 0) | (ids >= 7)).any()):
        raise ValueError("Unknown v1 pattern")
    if bool(((ids >= 5) & ~object_available.bool()).any()):
        raise ValueError("Object pattern requires valid object data")
    index = torch.arange(22, device=ids.device)
    joint = (
        (ids[:, None] == 0)
        | ((ids[:, None] == 1) & (index < 9))
        | ((ids[:, None] == 4) & ((index >= 9) & (index < 13)))
    )
    fingers = torch.arange(5, device=ids.device)
    tip = (ids[:, None] == 2) | (
        ((ids[:, None] == 3) | (ids[:, None] == 4) | (ids[:, None] == 6)) & (fingers < 2)
    )
    if full_reference:
        joint = torch.ones_like(joint)
        tip = torch.ones_like(tip)
    return joint, tip


def sample_patterns(object_available, weights, generator=None):
    weights = torch.as_tensor(weights, dtype=torch.float32, device=object_available.device)
    if weights.shape != (7,) or (weights < 0).any() or not torch.isfinite(weights).all():
        raise ValueError("Seven nonnegative weights required")
    probs = weights.expand(len(object_available), -1).clone()
    probs[~object_available.bool(), 5:] = 0
    if (probs.sum(-1) <= 0).any():
        raise ValueError("No eligible patterns for an episode")
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def schedule_modes(n, ratios, device, generator=None):
    if len(ratios) != 3 or any(v < 0 for v in ratios) or abs(sum(ratios) - 1) > 1e-6:
        raise ValueError("Schedule ratios must sum to one")
    return torch.multinomial(
        torch.tensor(ratios, device=device, dtype=torch.float32).expand(n, -1),
        1,
        generator=generator,
    ).squeeze(-1)


def switch_due(
    modes, phase_changed, phase_valid, elapsed_steps, random_probability, min_steps, random_draw
):
    # Missing semantic phase labels do not create fictional PREPARE/HOLD phases.
    return (
        ((modes == 1) & phase_valid & phase_changed)
        | ((modes == 2) & (random_draw < random_probability))
    ) & (elapsed_steps >= min_steps)
