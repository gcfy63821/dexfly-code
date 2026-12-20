"""Two command roles for one teacher: required joints or advisory grasp seed."""

import torch


def terminal_constraint_bonus(
    joint_error, tip_error, joint_required, step, lengths, hold_steps, weight
):
    """Reward each terminal step satisfying the actual requested tolerance."""
    satisfied = torch.where(joint_required, joint_error <= 0.1**2, tip_error <= 0.01**2)
    terminal = (step >= lengths - hold_steps) & (step < lengths)
    return weight * (satisfied & terminal).to(joint_error.dtype)


def tip_self_contact_penalty(net_forces, joint_required, weight):
    force = net_forces.norm(dim=-1).max(dim=-1).values
    return weight * torch.log1p(force) * (~joint_required).to(force.dtype)


def shared_teacher_observation(raw, tips, joint_required):
    """Append exact fingertip goals and a joint constraint bit to 140 fields.

    The first 88 fields retain q/dq/previous action and joint target OR seed;
    the next 52 fields retain measured context. A seed remains available when
    the joint constraint bit is zero; only the fingertip goal is required.
    """
    if raw.ndim != 2 or raw.shape[1] != 140 or tips.shape != (len(raw), 5, 3):
        raise ValueError("shared teacher requires raw140 and five fingertip targets")
    if not torch.isfinite(raw).all() or not torch.isfinite(tips).all():
        raise ValueError("shared teacher commands must be finite")
    required = torch.as_tensor(joint_required, device=raw.device, dtype=torch.bool)
    required = required.expand(len(raw)).to(raw.dtype)
    return torch.cat((raw, tips.flatten(1), required[:, None]), dim=-1)


def shared_tracking_reward(
    joint_error, tip_error, joint_required, joint_penalty=0.0, tip_distance_penalty=0.0
):
    """Use the requested constraint; never enforce the seed as a joint goal."""
    joint = torch.exp(-joint_error / 0.01) - joint_penalty * joint_error
    tips = torch.exp(-tip_error / 0.0001) - tip_distance_penalty * tip_error.sqrt()
    return torch.where(joint_required, joint, tips)


def dense_fingertip_reward(tip_squared_distances, joint_required, weight, distance_penalty=15.0):
    """Additional training signal for every tip; joint commands keep their reward."""
    per_tip = (
        torch.exp(-tip_squared_distances / 0.0001)
        - distance_penalty * tip_squared_distances.clamp_min(1e-12).sqrt()
    )
    return weight * per_tip.mean(-1) * (~joint_required).to(per_tip.dtype)


def expand_shared_teacher_actor(weights, previous):
    """Keep an old 140-field actor identical before learning the 16 new fields."""
    for name in weights:
        if not name.startswith(("actor.", "actor_obs_normalizer.")):
            continue
        old = previous[name]
        if weights[name].shape == old.shape:
            weights[name] = old
        elif name == "actor.0.weight" and weights[name].shape[1] == 156 and old.shape[1] == 140:
            weights[name].zero_()
            weights[name][:, :140] = old
        elif (
            name.startswith("actor_obs_normalizer.")
            and weights[name].shape == (1, 156)
            and old.shape == (1, 140)
        ):
            weights[name].fill_(1 if name.endswith(("_std", "_var")) else 0)
            weights[name][:, :140] = old
            if name.endswith("_std"):
                weights[name][:, 140:155] = 0.05
            if name.endswith("_var"):
                weights[name][:, 140:155] = 0.05**2
            if name.endswith("_mean"):
                weights[name][:, 155] = 0.5
            if name.endswith("_std"):
                weights[name][:, 155] = 0.5
            if name.endswith("_var"):
                weights[name][:, 155] = 0.25
        else:
            raise ValueError(f"incompatible shared teacher initialization: {name}")
    return weights


def contact_constraint_success(
    joint_squared_error,
    tip_squared_error,
    joint_required,
    object_relative_error,
    filtered_contact_forces,
):
    """Per-step conjunction of requested tracking and measured object holding."""
    tracking = torch.where(
        joint_required, joint_squared_error <= 0.1**2, tip_squared_error <= 0.01**2
    )
    return tracking & (object_relative_error <= 0.08) & (filtered_contact_forces > 0.5).any(-1)


def critic_time_features(step, lengths, control_dt):
    """Privileged finite-episode context: remaining fraction and seconds."""
    import math

    if step.ndim != 1 or lengths.shape != step.shape:
        raise ValueError("episode clock requires matching one-dimensional tensors")
    if not math.isfinite(control_dt) or control_dt <= 0:
        raise ValueError("control dt must be finite and positive")
    horizon = (lengths - 1).clamp_min(1).float()
    remaining = (horizon - step.float()).clamp_min(0)
    return torch.stack((remaining / horizon, remaining * control_dt), dim=-1)
