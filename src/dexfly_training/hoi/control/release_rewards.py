"""The three hand/contact rewards from dexx_release (2026-10-30).

Pure torch formulas; distances in metres, world velocities in m/s, forces in N.
Finger order: thumb, index, middle, ring, pinky. No contact labels are required.
"""

import torch

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
GROUPS = {f"{f}_tip": (f"{f}_fingertip",) for f in FINGERS}
GROUPS.update(
    level_1_joints=(
        "thumb_MCP_VL",
        "thumb_PP",
        "index_MCP_VL",
        "index_PP",
        "middle_MCP_VL",
        "middle_PP",
        "ring_MCP_VL",
        "ring_PP",
        "pinky_MC",
        "pinky_MCP_VL",
        "pinky_PP",
    ),
    level_2_joints=(
        "thumb_DP",
        "index_MP",
        "index_DP",
        "middle_MP",
        "middle_DP",
        "ring_MP",
        "ring_DP",
        "pinky_MP",
        "pinky_DP",
    ),
)
LINKS = tuple("right_" + name for names in GROUPS.values() for name in names)
SLICES = []
_start = 0
for _names in GROUPS.values():
    SLICES.append(slice(_start, _start + len(_names)))
    _start += len(_names)


def hand_tracking(actual, target):
    """Unweighted group sum; caller applies absolute=2 or relative=1.

    Average distances WITHIN each group before the exponential, as in Release.
    Inputs [N,25,3], using LINKS order (5 tips + 11 level1 + 9 level2).
    """
    if actual.shape != target.shape or actual.shape[-2:] != (len(LINKS), 3):
        raise ValueError("hand tracking requires matching [N,25,3] body positions")
    distance = (actual - target).norm(dim=-1)
    groups = torch.stack([distance[:, s].mean(-1) for s in SLICES], -1)
    sharpness = groups.new_tensor([100, 90, 80, 60, 60, 50, 40])
    weights = groups.new_tensor([0.9, 0.8, 0.75, 0.6, 0.6, 0.7, 0.5])
    return (torch.exp(-sharpness * groups) * weights).sum(-1)


def contact_weights(reference_distance):
    if reference_distance.ndim != 2 or reference_distance.shape[1] != 5:
        raise ValueError("reference distance must be [N,5]")
    return ((0.015 - reference_distance) / 0.010).clamp(0.0, 1.0)


def finger_contact(force_world, reference_distance):
    if force_world.shape != (*reference_distance.shape, 3):
        raise ValueError("forces must be [N,5,3]; do not pass aggregated magnitudes")
    masked = force_world * contact_weights(reference_distance)[..., None]
    return torch.exp(-1.0 / (masked.norm(dim=-1).sum(-1) + 1e-5))


def no_slip(tip_velocity_world, object_velocity_world, reference_distance):
    if tip_velocity_world.shape != (
        *reference_distance.shape,
        3,
    ) or object_velocity_world.shape != (len(reference_distance), 3):
        raise ValueError("expected tip [N,5,3] and object COM [N,3] velocities")
    speed = (tip_velocity_world - object_velocity_world[:, None]).norm(dim=-1)
    # Deliberately match Release COM velocity, not v + omega cross radius.
    return torch.exp(-2.0 * (speed * contact_weights(reference_distance)).sum(-1))
