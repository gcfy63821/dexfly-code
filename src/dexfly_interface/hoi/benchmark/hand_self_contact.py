"""Measured pad net contact feedback, distinct from object-filtered pad forces."""

import torch

from .hand_contact_context import PAD_BODIES


def self_pad_contact_features(net_forces, body_names):
    """Return five log1p(norm(force_N))/3 values in thumb-to-pinky order.

    Net forces include all collision partners; they do not identify contact pairs.
    Missing measurements must be supplied by the caller, never inferred from goals.
    """
    if net_forces.ndim != 3 or net_forces.shape[1:] != (len(body_names), 3):
        raise ValueError("net contact forces require (batch, body_count, 3)")
    if not torch.isfinite(net_forces).all():
        raise ValueError("net contact forces must be finite")
    canonical = [name.removeprefix("right_") for name in body_names]
    if any(canonical.count(name) != 1 for name in PAD_BODIES):
        raise ValueError("five distinct measured pad bodies are required")
    indices = [canonical.index(name) for name in PAD_BODIES]
    return torch.log1p(net_forces[:, indices].norm(dim=-1)) / 3


PHALANX_BODIES = tuple(
    ["thumb_MC", "thumb_PP", "thumb_DP"]
    + [
        f"{finger}_{segment}"
        for finger in ("index", "middle", "ring", "pinky")
        for segment in ("PP", "MP", "DP")
    ]
)


def phalanx_contact_features(net_forces, body_names, wrist_rotation):
    """Measured 15-link force vectors in wrist coordinates (45 continuous fields).

    Rotation maps wrist coordinates to world. Radial log compression preserves
    direction; net forces include every collision partner, without pair labels.
    """
    if net_forces.ndim != 3 or net_forces.shape[1:] != (len(body_names), 3):
        raise ValueError("net contact forces require (batch, body_count, 3)")
    if wrist_rotation.shape != (net_forces.shape[0], 3, 3):
        raise ValueError("wrist rotation requires (batch, 3, 3)")
    if not torch.isfinite(net_forces).all() or not torch.isfinite(wrist_rotation).all():
        raise ValueError("contact measurements and wrist rotation must be finite")
    canonical = [name.removeprefix("right_") for name in body_names]
    if any(canonical.count(name) != 1 for name in PHALANX_BODIES):
        raise ValueError("15 distinct measured phalanx bodies are required")
    indices = [canonical.index(name) for name in PHALANX_BODIES]
    local = torch.bmm(net_forces[:, indices], wrist_rotation)
    magnitude = local.norm(dim=-1, keepdim=True)
    compressed = local * (torch.log1p(magnitude) / magnitude.clamp_min(1e-8)) / 3
    return compressed.flatten(1)
