"""Reference feedforward only for joint commands visible to the actor."""

import torch


def visible_joint_residual(
    absolute_target, actions, action_scale, reference_q, joint_mask, residual_scale
):
    if not 0 < residual_scale <= 1:
        raise ValueError("joint_reference_residual_scale must be in (0, 1]")
    # Sanitize hidden labels: absent values must not affect control, even as NaNs.
    seed = torch.where(joint_mask, reference_q, absolute_target)
    residual_target = seed + residual_scale * action_scale * actions
    return torch.where(joint_mask, residual_target, absolute_target)
