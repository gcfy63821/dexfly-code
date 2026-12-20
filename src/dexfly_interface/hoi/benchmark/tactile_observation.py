"""Sensor-local signed force features; no simulator or object-state dependency."""

import torch


def aggregate_contact_vectors(vectors, counts, starts):
    """Sum packed PhysX contact vectors without reading unused buffer entries."""
    shape = counts.shape
    counts = counts.reshape(-1).long()
    starts = starts.reshape(-1).long()
    pairs = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
    offsets = torch.arange(len(pairs), device=counts.device) - torch.repeat_interleave(
        counts.cumsum(0) - counts, counts
    )
    indices = starts[pairs] + offsets
    result = torch.zeros(len(counts), 3, device=vectors.device, dtype=vectors.dtype)
    result.index_add_(0, pairs, vectors[indices])
    return result.reshape(*shape, 3)


def sensor_local_force_features(
    force_world_N, sensor_quat_wxyz, valid=None, scale_N=10.0, clip_N=40.0
):
    """Return signed Fx/Fy/Fz + valid bit for each of five fingertip sensors."""
    if force_world_N.ndim != 3 or force_world_N.shape[1:] != (5, 3):
        raise ValueError("Five force vectors required")
    if sensor_quat_wxyz.shape != (*force_world_N.shape[:2], 4):
        raise ValueError("Five sensor orientations required")
    if scale_N <= 0 or clip_N <= 0:
        raise ValueError("Positive force scales required")
    finite = torch.isfinite(force_world_N).all(-1) & torch.isfinite(sensor_quat_wxyz).all(-1)
    norms = sensor_quat_wxyz.norm(dim=-1)
    finite &= (norms - 1.0).abs() < 1e-3
    if valid is not None:
        finite &= valid.bool()
    force = torch.where(finite[..., None], force_world_N, torch.zeros_like(force_world_N))
    quat = torch.where(
        finite[..., None],
        sensor_quat_wxyz,
        torch.tensor([1.0, 0.0, 0.0, 0.0], device=force.device, dtype=force.dtype),
    )
    xyz = -quat[..., 1:]
    twice_cross = 2 * torch.linalg.cross(xyz, force, dim=-1)
    local = force + quat[..., :1] * twice_cross + torch.linalg.cross(xyz, twice_cross, dim=-1)
    return local.clamp(-clip_N, clip_N).flatten(1) / scale_N, finite.to(force.dtype)


def tactile_proprio_frame(
    q,
    dq,
    previous_action,
    wrist_q_dq,
    force_world_N,
    sensor_quat_wxyz,
    valid=None,
    scale_N=10.0,
    clip_N=40.0,
    palm_quat_wxyz=None,
):
    force, mask = sensor_local_force_features(
        force_world_N, sensor_quat_wxyz, valid, scale_N, clip_N
    )
    if palm_quat_wxyz is None:
        return torch.cat((q, dq, previous_action, wrist_q_dq, force, mask), dim=-1)
    palm_force, palm_mask = sensor_local_force_features(
        force_world_N, palm_quat_wxyz[:, None].expand(-1, 5, -1), valid, scale_N, clip_N
    )
    shared_mask = mask.bool() & palm_mask.bool()
    channels = shared_mask.repeat_interleave(3, dim=-1)
    force = torch.where(channels, force, torch.zeros_like(force))
    palm_force = torch.where(channels, palm_force, torch.zeros_like(palm_force))
    return torch.cat(
        (q, dq, previous_action, wrist_q_dq, force, palm_force, shared_mask.to(q.dtype)), dim=-1
    )


def bounded_force_score(force, threshold_N, penalty_threshold_N=None):
    """No incentive above threshold; excessive force earns a negative score."""
    magnitude = force.norm(dim=-1)
    penalty_threshold_N = threshold_N if penalty_threshold_N is None else penalty_threshold_N
    return (magnitude / threshold_N).clamp(max=1.0) - (
        (magnitude - penalty_threshold_N).clamp(min=0.0) / penalty_threshold_N
    ).square()
