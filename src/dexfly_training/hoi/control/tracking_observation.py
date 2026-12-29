"""Tracking measured-state layouts and explicit wrist-position warm start."""

import copy

import torch


def without_wrist_xy(frame):
    """Raw tactile113: finger channels0:66, wrist position starts66."""
    if frame.shape[-1] != 113:
        raise ValueError("Expected tactile113 frame")
    return torch.cat((frame[..., :66], frame[..., 68:]), -1)


def without_wrist_xyz(frame):
    if frame.shape[-1] != 113:
        raise ValueError("Expected tactile113 frame")
    return torch.cat((frame[..., :66], frame[..., 69:]), -1)


def history_indices(history_length, device=None, drop_xyz=False):
    return torch.tensor(
        [
            i * 113 + j
            for i in range(history_length)
            for j in range(113)
            if j not in ((66, 67, 68) if drop_xyz else (66, 67))
        ],
        device=device,
    )


def no_xy_checkpoint(data, target_state, history_length=8, drop_xyz=False):
    """Drop input columns/statistics; preserve encoders, heads, noise and value scale.

    Optimizer state is deliberately not restored across this input-size change.
    Critic's extra155 vector repeats wrist context at66:78; remove XY or XYZ too.
    drop_xyz=True supports the measured-palm relative-reference layout.
    """
    if any(data.get("tracking_config", {}).get(k, False) for k in ("no_wrist_xy", "no_wrist_xyz")):
        raise ValueError("Source already has no-wrist-XY layout")
    old = data["model_state_dict"]
    new = {}
    h = history_length
    history = history_indices(h, drop_xyz=drop_xyz)
    actor_state = torch.cat((history, torch.arange(113 * h, 113 * h + 16)))
    privileged = torch.tensor(
        [j for j in range(155) if j not in ((66, 67, 68) if drop_xyz else (66, 67))]
    )
    critic_state = torch.cat((actor_state, 113 * h + 16 + privileged))
    actor_input = torch.cat(
        (actor_state, torch.arange(113 * h + 16, old["actor.control.0.weight"].shape[-1]))
    )
    critic_input = torch.cat(
        (critic_state, torch.arange(113 * h + 16 + 155, old["critic.0.weight"].shape[-1]))
    )
    for key, target in target_state.items():
        if key.endswith("mask_indices"):
            new[key] = target.clone()
            continue
        value = old[key]
        if key == "actor.control.0.weight":
            value = value[:, actor_input.to(value.device)]
        elif key == "critic.0.weight":
            value = value[:, critic_input.to(value.device)]
        elif key.startswith("actor_obs_normalizer.stats.") and value.ndim == 2:
            value = value[:, actor_state.to(value.device)]
        elif key.startswith("critic_obs_normalizer.stats.") and value.ndim == 2:
            value = value[:, critic_state.to(value.device)]
        if value.shape != target.shape:
            raise ValueError(f"Warmstart shape mismatch {key}: {value.shape} vs {target.shape}")
        new[key] = value.clone()
    result = copy.copy(data)
    result["model_state_dict"] = new
    return result
