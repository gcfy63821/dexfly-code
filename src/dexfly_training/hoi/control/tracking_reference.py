"""Robot hand/object future references. Schema v1, meters/radians/seconds."""

import torch

from .geometry import conjugate, intrinsic_xyz_quaternion, multiply, relative_pose, rotate

SCHEMA_VERSION = "hand_hoi_tracking_robot_v1"
GROUPS = {
    "joint": slice(0, 22),
    "object_position": slice(22, 25),
    "object_rotation": slice(25, 31),
    "tips_object": slice(31, 46),
    "wrist_position": slice(46, 49),
    "wrist_rotation": slice(49, 55),
    "object_twist": slice(55, 61),
}
REF_DIM = 61


def rotation_6d(q):
    """First two rotation matrix columns, concatenated column-major; xyzw input."""
    x = torch.zeros_like(q[..., :3])
    x[..., 0] = 1
    y = torch.zeros_like(x)
    y[..., 1] = 1
    return torch.cat((rotate(q, x), rotate(q, y)), -1)


def rotation_matrix_from_6d(x):
    a = torch.nn.functional.normalize(x[..., :3], dim=-1)
    b = x[..., 3:] - a * (a * x[..., 3:]).sum(-1, keepdim=True)
    b = torch.nn.functional.normalize(b, dim=-1)
    return torch.stack((a, b, torch.linalg.cross(a, b)), -1)


def masked_reconstruction(prediction, target, field_mask, future_valid):
    """Equal group weighting, regardless of width; padding/targets have no gradient."""
    target = target.detach()
    mask = field_mask.bool() & future_valid.bool()[..., None]
    losses = {}
    missing = {}
    for name, sl in GROUPS.items():
        valid = mask[..., sl]
        error = torch.where(valid, prediction[..., sl] - target[..., sl], 0.0)
        losses[name] = error.square().sum() / valid.sum().clamp_min(1)
        missing[name] = (valid.sum() == 0).float()
    return torch.stack(list(losses.values())).mean(), losses, missing


def build_bank(cmd, fk):
    """Compute immutable geometry once per unique source; avoid FK in every PPO step."""
    unique = {}
    rows = []
    mapping = []
    for i, path in enumerate(cmd.cfg.sequences):
        pool = getattr(cmd, "sharpadex_full_pool", None)
        dynamic = pool is not None and bool(pool.env_is_dynamic[i])
        key = ("dynamic", i) if dynamic else ("static", str(path))
        if key not in unique:
            unique[key] = len(rows)
            rows.append(i)
        mapping.append(unique[key])
    idx = torch.tensor(rows, device=cmd.device)
    hand = cmd.ref_hand[idx]
    wrist = cmd.ref_wrist[idx]
    object_pos = cmd.ref_object_pos[idx]
    oq = cmd.ref_object_quat[idx][..., [1, 2, 3, 0]]
    shape = hand.shape[:2]
    tips = []
    flat = hand.reshape(-1, 22)
    for part in flat.split(2048):
        tips.append(fk(part))
    tips = torch.cat(tips).reshape(*shape, 5, 3)
    wq = intrinsic_xyz_quaternion(wrist[..., 3:])
    palm = wrist[..., :3] + wrist.new_tensor([0.0, 0.0, 0.2])
    relative = relative_pose(palm, wq, object_pos, oq)
    inv_object = conjugate(relative[..., 3:])
    tip_obj = rotate(
        inv_object[..., None, :].expand(*shape, 5, 4),
        tips - relative[..., :3, None].transpose(-1, -2),
    )
    bounds = cmd.robot.data.soft_joint_pos_limits[0, cmd.hand_ids]
    q = (hand - bounds.mean(-1)) / ((bounds[:, 1] - bounds[:, 0]) / 2).clamp_min(1e-6)

    # Reference object twist relative to the reference moving palm, expressed in palm axes.
    def derivative(x):
        out = torch.zeros_like(x)
        out[:, 1:-1] = (x[:, 2:] - x[:, :-2]) / (2 * cmd.dt)
        out[:, 0] = (x[:, 1] - x[:, 0]) / cmd.dt
        out[:, -1] = (x[:, -1] - x[:, -2]) / cmd.dt
        return out

    linear = derivative(relative[..., :3])
    delta = multiply(conjugate(relative[:, :-1, 3:]), relative[:, 1:, 3:])
    delta = torch.where(delta[..., 3:] < 0, -delta, delta)
    length = delta[..., :3].norm(dim=-1, keepdim=True)
    angular_local = (
        delta[..., :3]
        / length.clamp_min(1e-8)
        * (2 * torch.atan2(length, delta[..., 3:].clamp_min(1e-8)))
        / cmd.dt
    )
    angular = rotate(relative[:, :-1, 3:], angular_local)
    angular = torch.cat((angular, angular[:, -1:]), 1)

    def smooth(x):
        out = x.clone()
        out[:, 1:-1] = 0.25 * x[:, :-2] + 0.5 * x[:, 1:-1] + 0.25 * x[:, 2:]
        return out

    linear = smooth(linear)
    angular = smooth(angular)
    base = torch.cat(
        (
            q,
            relative[..., :3] / 0.2,
            rotation_6d(relative[..., 3:]),
            tip_obj.flatten(-2) / 0.1,
            torch.zeros((*shape, 3), device=cmd.device),
            rotation_6d(wq),
            linear / 0.5,
            angular / 5.0,
        ),
        -1,
    )
    mask = torch.ones_like(base, dtype=torch.bool)
    present = cmd.object_present[idx]
    for name in ["object_position", "object_rotation", "tips_object", "object_twist"]:
        mask[..., GROUPS[name]] &= present[:, None, None]
    valid = torch.arange(shape[1], device=cmd.device)[None, :] < cmd.valid_steps[idx, None]
    # Train-only stats; wrist delta is formed at runtime and has a physical .2m scale.
    active = mask & valid[..., None]
    counts = active.sum((0, 1)).clamp_min(1)
    mean = torch.where(active, base, 0.0).sum((0, 1)) / counts
    var = torch.where(active, (base - mean).square(), 0.0).sum((0, 1)) / counts
    std = var.sqrt().clamp_min(0.05)
    mean[46:55] = 0
    std[46:55] = 1
    return dict(
        features=base,
        mask=mask,
        wrist=wrist,
        palm=palm,
        wq=wq,
        lengths=cmd.valid_steps[idx],
        mapping=torch.tensor(mapping, device=cmd.device),
        mean=mean,
        std=std,
    )


def reference_batch(cmd, bank, frames=6, spacing_s=0.1, actual_palm=None):
    episode = bank["mapping"][cmd.env_episode]
    offsets = torch.round(torch.arange(frames, device=cmd.device) * spacing_s / cmd.dt).long()
    requested = cmd.time_step[:, None] + offsets
    valid = requested < bank["lengths"][episode, None]
    if getattr(cmd.cfg, "hold_steps_max", 0) > 0:
        # The final source frame remains a valid command during the appended
        # hold. `held_steps` counts elapsed hold time after reaching that frame.
        remaining = (cmd.held_step_target - cmd.held_steps).clamp_min(0)
        valid = requested < (bank["lengths"][episode, None] + remaining[:, None])
    index = requested.minimum(bank["lengths"][episode, None] - 1)
    features = bank["features"][episode[:, None], index].clone()
    mask = bank["mask"][episode[:, None], index]
    hand_lag = int(getattr(cmd, "tracking_hand_reference_lag_steps", 0))
    if hand_lag:
        if hand_lag < 0:
            raise ValueError("Hand reference lag must be nonnegative")
        hand_index = (requested - hand_lag).clamp(min=0).minimum(bank["lengths"][episode, None] - 1)
        hand_features = bank["features"][episode[:, None], hand_index]
        hand_mask = bank["mask"][episode[:, None], hand_index]
        # Retiming is confined to hand motion. Object goals and wrist motion
        # stay on the original reference clock.
        for name in ("joint", "tips_object"):
            sl = GROUPS[name]
            features[..., sl] = hand_features[..., sl]
            mask[..., sl] = hand_mask[..., sl]
    current_palm = bank["palm"][episode, cmd.time_step]
    current_q = bank["wq"][episode, cmd.time_step]
    target_palm = bank["palm"][episode[:, None], index]
    target_q = bank["wq"][episode[:, None], index]
    if actual_palm is not None:
        from .spatial_augmentation import transform_orientation, transform_position

        current_palm, current_q = actual_palm
        target_palm = transform_position(
            target_palm,
            cmd.spatial_pivot[:, None],
            cmd.spatial_translation[:, None],
            cmd.spatial_yaw[:, None],
        )
        target_q = transform_orientation(target_q[..., [3, 0, 1, 2]], cmd.spatial_yaw[:, None])[
            ..., [1, 2, 3, 0]
        ]
    future = relative_pose(
        current_palm[:, None].expand(-1, frames, -1),
        current_q[:, None].expand(-1, frames, -1),
        target_palm,
        target_q,
    )
    features[..., 46:49] = future[..., :3] / 0.2
    features[..., 49:55] = rotation_6d(future[..., 3:])
    return features, mask, valid


def pack_reference(features, mask, valid):
    return torch.cat(
        (features.flatten(1), mask.to(features.dtype).flatten(1), valid.to(features.dtype)), -1
    )


def actor_current_reference(packed, frames):
    """Keep only t's command; current object twist also uses future samples."""
    features, mask, valid = unpack_reference(packed, frames)
    features = features.clone()
    mask = mask.clone()
    valid = valid.clone()
    features[:, 1:] = 0
    mask[:, 1:] = False
    valid[:, 1:] = False
    features[:, 0, GROUPS["object_twist"]] = 0
    mask[:, 0, GROUPS["object_twist"]] = False
    return pack_reference(features, mask, valid)


def actor_goal_reference(
    packed,
    frames,
    object_present,
    terminal_object=None,
    seed_joint=None,
    contact_points_object=None,
    contact_normals_object=None,
    contact_mask=None,
):
    """Terminal object goal, optional seed/contact regions; free-hand current pose."""
    features, mask, valid = unpack_reference(actor_current_reference(packed, frames), frames)
    features = features.clone()
    mask = mask.clone()
    hoi = object_present.bool()
    for name in ("joint", "tips_object", "wrist_position", "wrist_rotation"):
        sl = GROUPS[name]
        mask[hoi, 0, sl] = False
        features[hoi, 0, sl] = 0
    for name in ("object_position", "object_rotation", "wrist_position", "wrist_rotation"):
        sl = GROUPS[name]
        mask[~hoi, 0, sl] = False
        features[~hoi, 0, sl] = 0
    if terminal_object is not None:
        if terminal_object.shape != (packed.shape[0], 9):
            raise ValueError("Terminal object goal must be [env,9]")
        features[hoi, 0, GROUPS["object_position"]] = terminal_object[hoi, :3]
        features[hoi, 0, GROUPS["object_rotation"]] = terminal_object[hoi, 3:]
        mask[hoi, 0, GROUPS["object_position"]] = True
        mask[hoi, 0, GROUPS["object_rotation"]] = True
    if seed_joint is not None:
        if seed_joint.shape != (packed.shape[0], 22):
            raise ValueError("Static grasp seed must be [env,22]")
        features[hoi, 0, GROUPS["joint"]] = seed_joint[hoi]
        mask[hoi, 0, GROUPS["joint"]] = True
    if (contact_points_object is None) != (contact_mask is None) or (
        contact_normals_object is None
    ) != (contact_mask is None):
        raise ValueError("Static contact points, normals and mask must be supplied together")
    if contact_points_object is not None:
        if (
            contact_points_object.shape != (packed.shape[0], 5, 3)
            or contact_normals_object.shape != (packed.shape[0], 5, 3)
            or contact_mask.shape != (packed.shape[0], 5)
        ):
            raise ValueError(
                "Static object-frame contact goals need [env,5,3] points/normals and [env,5] mask"
            )
        contact_mask = contact_mask.bool() & hoi[:, None]
        sl = GROUPS["tips_object"]
        features[hoi, 0, sl] = torch.where(
            contact_mask[hoi, :, None], contact_points_object[hoi] / 0.1, 0
        ).reshape(-1, 15)
        mask[hoi, 0, sl] = contact_mask[hoi].repeat_interleave(3, dim=-1)
        # Static command token: slot 1 holds surface normals, not future motion.
        features[hoi, 1, sl] = torch.where(
            contact_mask[hoi, :, None], contact_normals_object[hoi], 0
        ).reshape(-1, 15)
        mask[hoi, 1, sl] = contact_mask[hoi].repeat_interleave(3, dim=-1)
        valid[hoi, 1] = contact_mask[hoi].any(-1)
    return pack_reference(features, mask, valid)


def critic_contact_goal_reference(
    packed, frames, contact_points_object, contact_normals_object, contact_mask
):
    """Expose the same static contact command to the privileged value function."""
    features, mask, valid = unpack_reference(packed, frames)
    n = packed.shape[0]
    if (
        contact_points_object.shape != (n, 5, 3)
        or contact_normals_object.shape != (n, 5, 3)
        or contact_mask.shape != (n, 5)
    ):
        raise ValueError("Critic contact goal needs [env,5,3] points/normals and [env,5] mask")
    required = contact_mask.bool()
    sl = GROUPS["tips_object"]
    features[:, 0, sl] = torch.where(required[..., None], contact_points_object / 0.1, 0).reshape(
        n, 15
    )
    mask[:, 0, sl] = required.repeat_interleave(3, dim=-1)
    features[:, 1, sl] = torch.where(required[..., None], contact_normals_object, 0).reshape(n, 15)
    mask[:, 1, sl] = required.repeat_interleave(3, dim=-1)
    valid[:, 1] = required.any(-1)
    return pack_reference(features, mask, valid)


def unpack_reference(packed, frames):
    width = frames * REF_DIM
    if packed.shape[-1] != 2 * width + frames:
        raise ValueError("Wrong Tracking reference packed width")
    return (
        packed[..., :width].reshape(-1, frames, REF_DIM),
        packed[..., width : 2 * width].reshape(-1, frames, REF_DIM).bool(),
        packed[..., 2 * width :].bool(),
    )
