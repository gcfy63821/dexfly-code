"""Pure tensor utilities for contact-conditioned Tracking tasks."""

import torch


def contact_goal_region_score(min_distance, measured_contact, required_mask, radius_m):
    """Score measured pad contacts inside the commanded object-local patches."""
    if (
        min_distance.shape != measured_contact.shape
        or min_distance.shape != required_mask.shape
        or min_distance.shape != radius_m.shape
    ):
        raise ValueError(
            "contact goal distances, contact, mask and radii must have identical [env,5] shapes"
        )
    required_mask = required_mask.bool()
    measured_contact = measured_contact.bool()
    if bool((radius_m[required_mask] <= 0).any()) or not torch.isfinite(radius_m).all():
        raise ValueError("active contact goal radii must be positive and finite")
    weight = required_mask.to(min_distance.dtype)
    per_finger = torch.exp(-0.5 * (min_distance / radius_m.clamp_min(1e-6)).square())
    per_finger = per_finger * measured_contact.to(per_finger.dtype)
    return (per_finger * weight).sum(-1) / weight.sum(-1).clamp_min(1.0)
