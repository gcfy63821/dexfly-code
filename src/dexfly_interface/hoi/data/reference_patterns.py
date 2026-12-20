"""Semantic reference masks: absent targets are unspecified constraints."""

import torch

from dexfly_interface.hoi.robots.constants import HAND_JOINT_SUFFIXES

PATTERNS = ("full_joint", "partial_joint", "full_tip", "partial_tip", "joint_tip")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def pattern_masks(ids):
    joint = torch.zeros((len(ids), 22), dtype=torch.bool, device=ids.device)
    tip = torch.zeros((len(ids), 5), dtype=torch.bool, device=ids.device)
    groups = torch.tensor(
        [[name.startswith(f + "_") for name in HAND_JOINT_SUFFIXES] for f in FINGERS],
        device=ids.device,
    )
    for row, kind in enumerate(ids.tolist()):
        if kind == 0:
            joint[row] = True
        elif kind == 1:
            joint[row] = groups[:2].any(0)  # thumb + index
        elif kind == 2:
            tip[row] = True
        elif kind == 3:
            tip[row, :2] = True  # thumb + index
        elif kind == 4:
            joint[row] = groups[2]
            tip[row, :2] = True  # middle joints + pinch tips
        else:
            raise ValueError(f"Unknown pattern {kind}")
    return joint, tip


def masked_reference(q, tips, joint_mask, tip_mask):
    return torch.cat(
        (
            torch.where(joint_mask, q, 0.0),
            torch.where(tip_mask[..., None], tips, 0.0).flatten(1),
            joint_mask.to(q.dtype),
            tip_mask.to(q.dtype),
        ),
        dim=-1,
    )


def constrained_hand_reward(
    actual_q, goal_q, actual_tip, goal_tip, joint_mask, tip_mask, joint_std=0.3, tip_std=0.01
):
    jcount = joint_mask.sum(-1)
    tcount = tip_mask.sum(-1)
    jerror = ((actual_q - goal_q).square() * joint_mask).sum(-1) / jcount.clamp(min=1)
    terror = ((actual_tip - goal_tip).square().sum(-1) * tip_mask).sum(-1) / tcount.clamp(min=1)
    return (
        torch.exp(-jerror / joint_std**2) * (jcount > 0)
        + torch.exp(-terror / tip_std**2) * (tcount > 0)
    ) / ((jcount > 0).int() + (tcount > 0).int()).clamp(min=1)


def hand_tracking_reward(
    actual_q,
    goal_q,
    actual_tip,
    goal_tip,
    joint_mask,
    tip_mask,
    reference_scope="full",
    joint_std=0.3,
    tip_std=0.04,
):
    """Full trajectory imitation reward independent of actor target visibility.

    Masked scope exists for evaluating checkpoints trained with the old recipe.
    """
    if reference_scope not in ("full", "masked"):
        raise ValueError("reference_scope must be full or masked")
    if joint_std <= 0 or tip_std <= 0:
        raise ValueError("Tracking reward scales must be positive")
    if reference_scope == "full":
        joint_mask = torch.ones_like(actual_q, dtype=torch.bool)
        tip_mask = torch.ones_like(actual_tip[..., 0], dtype=torch.bool)
    return constrained_hand_reward(
        actual_q,
        goal_q,
        actual_tip,
        goal_tip,
        joint_mask,
        tip_mask,
        joint_std=joint_std,
        tip_std=tip_std,
    )
