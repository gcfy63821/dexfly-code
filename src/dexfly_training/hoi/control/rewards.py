"""Goal-visible tracking and measured, task-dependent contact stability."""

import torch


def dexx_hand_tracking(actual_q, goal_q, actual_tip, goal_tip, wide_scale=0.04):
    """DEXX per-finger distance rewards plus a wide range and joint tracking.

    Full reference supplies reward in every mask mode; hidden fields remain
    absent from the actor. No contact labels or executed-control labels are used.
    """
    distance = (actual_tip - goal_tip).norm(dim=-1)
    sharp = distance.new_tensor([100.0, 90.0, 80.0, 60.0, 60.0])
    weights = distance.new_tensor([0.9, 0.8, 0.75, 0.6, 0.6])
    tip = (
        2 * weights * (torch.exp(-sharp * distance) + 0.25 * torch.exp(-distance / wide_scale))
    ).sum(-1)
    joint = torch.exp(-(actual_q - goal_q).square().mean(-1) / 0.3**2)
    return tip + joint


from dexfly_training.hoi.benchmark.tactile_observation import bounded_force_score
from dexfly_training.hoi.data.reference_patterns import constrained_hand_reward

from .geometry import surface_velocity


def tracking_score(
    actual_q, goal_q, actual_tip, goal_tip, joint_mask, tip_mask, joint_std=0.3, tip_std=0.04
):
    # Sanitize absent values before subtraction: NaN*0 is still NaN.
    goal_q = torch.where(joint_mask, goal_q, actual_q)
    goal_tip = torch.where(tip_mask[..., None], goal_tip, actual_tip)
    return constrained_hand_reward(
        actual_q, goal_q, actual_tip, goal_tip, joint_mask, tip_mask, joint_std, tip_std
    )


def unwanted_slip(
    tip_velocity, object_velocity, object_angular_velocity, tip_xyz, object_xyz, contact, enabled
):
    surface = surface_velocity(
        object_velocity[:, None].expand_as(tip_velocity),
        object_angular_velocity[:, None].expand_as(tip_velocity),
        tip_xyz,
        object_xyz[:, None],
    )
    speed = (tip_velocity - surface).norm(dim=-1)
    return (speed * contact).sum(-1) / contact.sum(-1).clamp_min(1) * enabled


def unwanted_link_slip(
    link_velocity,
    object_velocity,
    object_angular_velocity,
    link_xyz,
    object_xyz,
    contact_force,
    link_names,
    enabled,
    min_force_N=0.5,
):
    """Equal-weight per-finger surface slip from actual object-filtered link contacts."""
    if (
        link_velocity.ndim != 3
        or link_velocity.shape[-1] != 3
        or link_xyz.shape != link_velocity.shape
    ):
        raise ValueError("Expected link velocity and position shaped [env,links,3]")
    if contact_force.shape != link_velocity.shape[:2] or contact_force.shape[1] != len(link_names):
        raise ValueError("Expected [env,links] contact forces matching link_names")
    if object_velocity.shape != (len(link_velocity), 3) or object_angular_velocity.shape != (
        len(link_velocity),
        3,
    ):
        raise ValueError("Expected object linear and angular velocities shaped [env,3]")
    if object_xyz.shape != (len(link_velocity), 3) or enabled.shape != (len(link_velocity),):
        raise ValueError("Expected object positions and enabled mask per environment")
    surface = object_velocity[:, None, :] + torch.cross(
        object_angular_velocity[:, None, :].expand_as(link_velocity),
        link_xyz - object_xyz[:, None, :],
        dim=-1,
    )
    speed = (link_velocity - surface).norm(dim=-1)
    per_finger = []
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        indices = [i for i, name in enumerate(link_names) if name.startswith(finger + "_")]
        if not indices:
            raise ValueError(f"Missing contact links for {finger}")
        force = contact_force[:, indices]
        total = force.sum(-1)
        slip = (speed[:, indices] * force).sum(-1) / total.clamp_min(1e-6)
        per_finger.append(torch.where(total >= min_force_N, slip, torch.zeros_like(slip)))
    values = torch.stack(per_finger, -1)
    active = torch.stack(
        [
            contact_force[
                :, [i for i, name in enumerate(link_names) if name.startswith(finger + "_")]
            ].sum(-1)
            >= min_force_N
            for finger in ("thumb", "index", "middle", "ring", "pinky")
        ],
        -1,
    )
    return (values * active).sum(-1) / active.sum(-1).clamp_min(1) * enabled


def penalty_force(force, valid, saturation_N=5.0, penalty_N=20.0):
    """Average finger scores within each environment, preserving the batch axis."""
    # Link aggregation yields [env, finger] magnitudes. The score function
    # expects a final vector axis, as in the [env, finger, xyz] tactile path.
    if force.ndim == 2:
        force = force.unsqueeze(-1)
    return bounded_force_score(force, saturation_N, penalty_N).mean(-1) * valid


def lift_contact_score(actual_lift, desired_lift, contact_count, valid, min_lift=0.02):
    """Reward goal-directed lifting only while at least two fingers support the object."""
    active = valid.bool() & (desired_lift >= min_lift)
    progress = (actual_lift / desired_lift.clamp_min(min_lift)).clamp(0.0, 1.0)
    return progress * (contact_count >= 2).to(progress.dtype) * active.to(progress.dtype)


def aggregate_finger_contact_forces(link_force_magnitudes, link_names):
    """Sum object-filtered link contact magnitudes into five finger loads.

    ``link_force_magnitudes`` is privileged simulation contact data.  It is a
    training/reward signal and must not be added to the student observation.
    Palm links are ignored because they do not identify a supporting finger.
    """
    fingers = ("thumb", "index", "middle", "ring", "pinky")
    if link_force_magnitudes.ndim != 2 or link_force_magnitudes.shape[1] != len(link_names):
        raise ValueError("Expected (num_envs, num_links) forces matching link_names")
    if not torch.isfinite(link_force_magnitudes).all() or (link_force_magnitudes < 0).any():
        raise ValueError("Link contact magnitudes must be finite and nonnegative")
    result = []
    for finger in fingers:
        indices = [i for i, name in enumerate(link_names) if name.startswith(finger + "_")]
        if not indices:
            raise ValueError(f"Missing contact links for {finger}")
        result.append(link_force_magnitudes[:, indices].sum(-1))
    return torch.stack(result, dim=-1)


def goal_position_score(actual, goal, valid, std=0.05):
    target = torch.where(valid[:, None], goal, actual)
    return torch.exp(-(actual - target).square().sum(-1) / std**2) * valid


def fine_pose_score(
    position_error, angle_error, valid, position_radius=0.03, rotation_radius=0.5235987755982988
):
    """Joint pose bonus within the precision region; peaks at exact alignment."""
    position_error = torch.where(valid, position_error, torch.zeros_like(position_error))
    angle_error = torch.where(valid, angle_error, torch.zeros_like(angle_error))
    position = (1 - (position_error / position_radius).square()).clamp_min(0.0)
    rotation = (1 - (angle_error / rotation_radius).square()).clamp_min(0.0)
    return position * rotation * valid
