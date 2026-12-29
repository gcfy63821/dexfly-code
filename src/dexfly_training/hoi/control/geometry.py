"""SE3 helpers using xyzw quaternions at the v1 public interface."""

import torch


def multiply(a, b):
    av, bv = a[..., :3], b[..., :3]
    return torch.cat(
        (
            a[..., 3:] * bv + b[..., 3:] * av + torch.linalg.cross(av, bv),
            a[..., 3:] * b[..., 3:] - (av * bv).sum(-1, keepdim=True),
        ),
        -1,
    )


def conjugate(q):
    return torch.cat((-q[..., :3], q[..., 3:]), -1)


def rotate(q, v):
    t = 2 * torch.linalg.cross(q[..., :3], v)
    return v + q[..., 3:] * t + torch.linalg.cross(q[..., :3], t)


def relative_pose(wrist_xyz, wrist_xyzw, object_xyz, object_xyzw):
    inverse = conjugate(wrist_xyzw)
    return torch.cat((rotate(inverse, object_xyz - wrist_xyz), multiply(inverse, object_xyzw)), -1)


def intrinsic_xyz_quaternion(angles):
    pieces = []
    for i in range(3):
        part = torch.zeros((*angles.shape[:-1], 4), device=angles.device, dtype=angles.dtype)
        part[..., i] = torch.sin(angles[..., i] / 2)
        part[..., 3] = torch.cos(angles[..., i] / 2)
        pieces.append(part)
    return multiply(multiply(pieces[0], pieces[1]), pieces[2])


def rotation_error(actual, goal, symmetries=None, continuous_axis=None):
    actual = actual / actual.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    goal = goal / goal.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    if continuous_axis is not None:
        axis = torch.as_tensor(continuous_axis, device=actual.device, dtype=actual.dtype).expand_as(
            actual[..., :3]
        )
        axis = axis / axis.norm(dim=-1, keepdim=True)
        dot = (rotate(actual, axis) * rotate(goal, axis)).sum(-1).clamp(-1, 1)
        return torch.acos(dot)
    if symmetries is None:
        dot = (actual * goal).sum(-1).abs().clamp(0, 1)
    else:
        equivalent = multiply(goal[..., None, :], symmetries.expand(*goal.shape[:-1], -1, -1))
        dot = (actual[..., None, :] * equivalent).sum(-1).abs().amax(-1).clamp(0, 1)
    return 2 * torch.acos(dot)


def surface_velocity(object_velocity, object_angular_velocity, contact_xyz, object_xyz):
    return object_velocity + torch.linalg.cross(object_angular_velocity, contact_xyz - object_xyz)
