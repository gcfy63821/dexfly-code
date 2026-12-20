"""Read measured object-specific contact regions without exposing them to actors."""

import torch


def read_contact_regions(sensor, dt):
    force, point, normal, _, counts, starts = sensor.contact_physx_view.get_contact_data(dt=dt)
    counts, starts = counts.flatten().long(), starts.flatten().long()
    rows = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
    position = torch.zeros(len(counts), 3, device=point.device, dtype=point.dtype)
    vector = torch.zeros_like(position)
    weight = torch.zeros(len(counts), device=force.device, dtype=force.dtype)
    if rows.numel():
        if rows.numel() >= len(force):
            raise RuntimeError(
                "contact data buffer reached capacity; increase max_contact_data_count_per_prim"
            )
        blocks = counts.cumsum(0) - counts
        index = starts[rows] + torch.arange(rows.numel(), device=rows.device) - blocks[rows]
        forces = force[index].flatten().abs()
        weight.index_add_(0, rows, forces)
        position.index_add_(0, rows, point[index] * forces[:, None])
        vector.index_add_(0, rows, normal[index] * forces[:, None])
    position /= weight.clamp(min=1e-8)[:, None]
    length = vector.norm(dim=-1)
    vector /= length.clamp(min=1e-8)[:, None]
    # Surface outward normal is the direction of the object's normal reaction
    # on the sensed hand body. Resolve the API pair-order sign explicitly.
    measured_force = sensor.data.force_matrix_w.reshape(-1, 3)
    vector *= torch.where((vector * measured_force).sum(-1, keepdim=True) < 0, -1.0, 1.0)
    valid = (weight > 1e-8) & (length > 1e-8)
    position *= valid[:, None]
    vector *= valid[:, None]
    return position, vector, valid


def read_object_contact_regions(sensor, dt, object_pos_w, object_quat_w, force_threshold=0.5):
    """Read one body's measured contact patch in the object's local frame.

    Returns point, outward normal, validity and measured pair-force magnitude.
    Invalid rows are zero-filled and must be ignored through the returned mask.
    The contact sensor must be filtered to the object body.
    """
    if force_threshold < 0:
        raise ValueError("force_threshold must be nonnegative")
    position_w, normal_w, valid = read_contact_regions(sensor, dt)
    object_pos_w = torch.as_tensor(object_pos_w, device=position_w.device, dtype=position_w.dtype)
    object_quat_w = torch.as_tensor(object_quat_w, device=position_w.device, dtype=position_w.dtype)
    if object_pos_w.shape != position_w.shape or object_quat_w.shape != (len(position_w), 4):
        raise ValueError("object poses must have shapes (num_envs, 3) and (num_envs, 4)")

    # Isaac quaternions use wxyz. A row vector multiplied by R is equivalent
    # to applying R.T to a world-space column vector.
    q_norm = object_quat_w.norm(dim=-1, keepdim=True)
    if (
        not torch.isfinite(object_pos_w).all()
        or not torch.isfinite(object_quat_w).all()
        or (q_norm < 1e-8).any()
    ):
        raise ValueError("object pose must be finite with a nonzero quaternion")
    q = object_quat_w / q_norm
    w, x, y, z = q.unbind(-1)
    rotation = torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(-1, 3, 3)
    pair_force = sensor.data.force_matrix_w[:, 0, 0, :].norm(dim=-1)
    valid = valid & (pair_force > force_threshold)
    point_object = torch.bmm((position_w - object_pos_w).unsqueeze(1), rotation).squeeze(1)
    normal_object = torch.bmm(normal_w.unsqueeze(1), rotation).squeeze(1)
    point_object = torch.where(valid[:, None], point_object, 0)
    normal_object = torch.where(valid[:, None], normal_object, 0)
    return point_object, normal_object, valid, pair_force
