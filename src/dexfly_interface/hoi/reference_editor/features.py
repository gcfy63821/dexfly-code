"""Rebuild all 61 SONIC reference fields; no old temporal bank is consumed."""

import torch

from ..system0_v1.geometry import conjugate, multiply, relative_pose, rotate
from ..system0_v1.sonic_reference import pack_reference, rotation_6d


def encode_reference(
    q,
    palm_xyz,
    palm_xyzw,
    object_xyz,
    object_xyzw,
    palm_linear,
    palm_angular,
    object_linear,
    object_angular,
    actual_xyz,
    actual_xyzw,
    bounds,
    fk,
    object_present=None,
):
    """B×F world poses/velocities, xyzw; velocities are in world axes.

    Inputs must already use the edited current-button timeline. Explicit actual
    current palm anchors wrist goals. Object twist is relative to the moving
    target palm, not world twist and not derivative of an old reference cache.
    """
    b, f, _ = q.shape
    relative = relative_pose(palm_xyz, palm_xyzw, object_xyz, object_xyzw)
    tips = fk(q.reshape(-1, 22)).reshape(b, f, 5, 3)
    tip_object = rotate(
        conjugate(relative[..., 3:])[..., None, :].expand(-1, -1, 5, -1),
        tips - relative[..., :3, None].transpose(-1, -2),
    )
    inv = conjugate(palm_xyzw)
    linear = rotate(
        inv, object_linear - palm_linear - torch.linalg.cross(palm_angular, object_xyz - palm_xyz)
    )
    angular = rotate(inv, object_angular - palm_angular)
    wrist = relative_pose(
        actual_xyz[:, None, :].expand(-1, f, -1),
        actual_xyzw[:, None, :].expand(-1, f, -1),
        palm_xyz,
        palm_xyzw,
    )
    normalized = (q - bounds.mean(-1)) / ((bounds[:, 1] - bounds[:, 0]) / 2).clamp_min(1e-6)
    feature = torch.cat(
        (
            normalized,
            relative[..., :3] / 0.2,
            rotation_6d(relative[..., 3:]),
            tip_object.flatten(-2) / 0.1,
            wrist[..., :3] / 0.2,
            rotation_6d(wrist[..., 3:]),
            linear / 0.5,
            angular / 5.0,
        ),
        -1,
    )
    mask = torch.ones_like(feature, dtype=torch.bool)
    if object_present is not None:
        mask[:, :, 22:46] &= object_present[:, None, None]
        mask[:, :, 55:61] &= object_present[:, None, None]
    # A held reference is valid at every horizon. Waiting time cannot leak via padding.
    valid = torch.ones((b, f), device=q.device, dtype=torch.bool)
    return pack_reference(feature, mask, valid)


def encode_timeline_samples(
    q,
    wrist,
    pos,
    quat,
    old_wrist,
    old_pos,
    old_quat,
    actual_pos,
    actual_q,
    bounds,
    fk,
    object_present,
    dt,
):
    """Shared training/evaluation encoder; source quaternions use wxyz."""
    from ..system0_v1.geometry import conjugate, intrinsic_xyz_quaternion

    palm = wrist[..., :3] + wrist.new_tensor([0.0, 0.0, 0.2])
    old_palm = old_wrist[..., :3] + old_wrist.new_tensor([0.0, 0.0, 0.2])
    palm_q = intrinsic_xyz_quaternion(wrist[..., 3:])
    old_palm_q = intrinsic_xyz_quaternion(old_wrist[..., 3:])
    object_q = quat[..., [1, 2, 3, 0]]
    old_object_q = old_quat[..., [1, 2, 3, 0]]

    def angular(now, before):
        delta = multiply(now, conjugate(before))
        delta = torch.where(delta[..., 3:] < 0, -delta, delta)
        length = delta[..., :3].norm(dim=-1, keepdim=True)
        return (
            delta[..., :3]
            / length.clamp_min(1e-8)
            * (2 * torch.atan2(length, delta[..., 3:].clamp_min(1e-8)))
            / dt
        )

    return encode_reference(
        q,
        palm,
        palm_q,
        pos,
        object_q,
        (palm - old_palm) / dt,
        angular(palm_q, old_palm_q),
        (pos - old_pos) / dt,
        angular(object_q, old_object_q),
        actual_pos,
        actual_q,
        bounds,
        fk,
        object_present,
    )
