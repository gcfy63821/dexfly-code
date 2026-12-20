"""Tensor formulas for the button-conditioned teacher reward revision.

These functions do not infer a contact command from missing labels. The caller
must supply the active reference/schedule masks and object-filtered link forces.
"""

import torch


def object_link_forces(env) -> torch.Tensor:
    """Read object-filtered forces for every instrumented hand contact link."""
    from dexfly_interface.hoi.tasks.manager_based.sharpa_hand_local.hand_local_env_cfg import (
        CONTACT_BODIES,
    )

    forces = []
    for body in CONTACT_BODIES:
        matrix = env.scene[f"grasp_{body}"].data.force_matrix_w
        if matrix is None:
            raise RuntimeError(f"Missing object-filtered force sensor: {body}")
        forces.append(matrix[:, 0, 0, :])
    return torch.stack(forces, dim=1)


def joint_pose_score(q: torch.Tensor, target: torch.Tensor, sigma_rad: float = 0.3) -> torch.Tensor:
    """One if matched; exp(-1) at 0.3 rad RMS error across the 22 joints."""
    error = (q - target).square().mean(dim=-1)
    return torch.exp(-error / sigma_rad**2)


def capped_finger_contact(
    finger_force_w: torch.Tensor,
    reference_distance_m: torch.Tensor,
    target_force_n: float = 3.0,
) -> torch.Tensor:
    """Contact score with no reward increase above the per-finger force target."""
    if (
        finger_force_w.shape[-2:] != (5, 3)
        or reference_distance_m.shape != finger_force_w.shape[:-1]
    ):
        raise ValueError("Expected five 3D finger forces and five reference distances")
    weights = ((0.015 - reference_distance_m) / 0.010).clamp(0.0, 1.0)
    achieved = (finger_force_w.norm(dim=-1) / target_force_n).clamp(0.0, 1.0)
    return (weights * achieved).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1.0)


def full_hand_overforce(link_force_w: torch.Tensor, threshold_n: float = 15.0) -> torch.Tensor:
    """Penalize the worst object-contacting hand link, including palm/phalanges."""
    if link_force_w.ndim != 3 or link_force_w.shape[-1] != 3:
        raise ValueError("Expected [environments, hand links, xyz]")
    excess = ((link_force_w.norm(dim=-1) - threshold_n).clamp_min(0.0) / threshold_n).square()
    return excess.amax(dim=-1)


def forbidden_contact(
    link_force_w: torch.Tensor, forbidden: torch.Tensor, threshold_n: float = 0.5
) -> torch.Tensor:
    """Binary violation only while the schedule explicitly forbids contact."""
    if forbidden.ndim != 1 or forbidden.shape[0] != link_force_w.shape[0]:
        raise ValueError("Expected one forbidden-contact flag per environment")
    return forbidden.to(link_force_w.dtype) * (
        link_force_w.norm(dim=-1).amax(dim=-1) >= threshold_n
    )


def raw_action_excess(raw_action: torch.Tensor) -> torch.Tensor:
    """Mean squared excess outside the normalized [-1, 1] action range."""
    if raw_action.shape[-1] != 22:
        raise ValueError("Expected 22 unclipped normalized actions")
    return (raw_action.abs() - 1.0).clamp_min(0.0).square().mean(dim=-1)
