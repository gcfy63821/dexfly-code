"""Per-reset planar rigid transforms; wrist coordinates use intrinsic XYZ angles."""

import torch

from .geometry import intrinsic_xyz_quaternion, multiply


def transform_position(position, pivot, translation, yaw):
    delta = position - pivot
    c, s = torch.cos(yaw), torch.sin(yaw)
    rotated = torch.stack(
        (
            c * delta[..., 0] - s * delta[..., 1],
            s * delta[..., 0] + c * delta[..., 1],
            delta[..., 2],
        ),
        -1,
    )
    return rotated + pivot + translation


def transform_orientation(wxyz, yaw):
    q = torch.zeros_like(wxyz)
    q[..., 2] = torch.sin(yaw / 2)
    q[..., 3] = torch.cos(yaw / 2)
    return multiply(q, wxyz[..., [1, 2, 3, 0]])[..., [3, 0, 1, 2]]


def transform_wrist(wrist, pivot, translation, yaw):
    result = wrist.clone()
    offset = wrist.new_tensor([0.0, 0.0, 0.2])
    result[..., :3] = transform_position(wrist[..., :3] + offset, pivot, translation, yaw) - offset
    quaternion = intrinsic_xyz_quaternion(wrist[..., 3:])
    q = transform_orientation(quaternion[..., [3, 0, 1, 2]], yaw)[..., [1, 2, 3, 0]]
    x, y, z, w = q.unbind(-1)
    # R = Rx(a) Ry(b) Rz(c), including a stable gimbal-lock branch.
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - z * w)
    r02 = 2 * (x * z + y * w)
    r12 = 2 * (y * z - x * w)
    r22 = 1 - 2 * (x * x + y * y)
    b = torch.asin(r02.clamp(-1, 1))
    a = torch.atan2(-r12, r22)
    c = torch.atan2(-r01, r00)
    singular = torch.abs(torch.cos(b)) < 1e-5
    a = torch.where(
        singular, torch.atan2(2 * (x * y + z * w), 1 - 2 * (x * x + z * z)) * torch.sign(r02), a
    )
    c = torch.where(singular, torch.zeros_like(c), c)
    angles = torch.stack((a, b, c), -1)
    alternate = torch.stack((a + torch.pi, torch.pi - b, c + torch.pi), -1)
    angles = angles + 2 * torch.pi * torch.round((wrist[..., 3:] - angles) / (2 * torch.pi))
    alternate = alternate + 2 * torch.pi * torch.round(
        (wrist[..., 3:] - alternate) / (2 * torch.pi)
    )
    angles = torch.where(
        (
            (alternate - wrist[..., 3:]).square().sum(-1)
            < (angles - wrist[..., 3:]).square().sum(-1)
        )[..., None],
        alternate,
        angles,
    )
    # Keep equivalent angles near the source to avoid gratuitous 2pi target jumps.
    result[..., 3:] = angles + 2 * torch.pi * torch.round(
        (wrist[..., 3:] - angles) / (2 * torch.pi)
    )
    return torch.where(
        (yaw == 0)[..., None], torch.cat((result[..., :3], wrist[..., 3:]), -1), result
    )


def spatial_curriculum_scale(step, start_steps=0, ramp_steps=0):
    """No curriculum when ramp=0; otherwise zero warmup then linear growth."""
    if start_steps < 0 or ramp_steps < 0:
        raise ValueError("Curriculum steps must be nonnegative")
    if ramp_steps == 0:
        return 1.0
    return min(1.0, max(0.0, (step - start_steps) / ramp_steps))
