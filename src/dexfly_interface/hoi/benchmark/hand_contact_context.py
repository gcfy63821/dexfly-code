"""Observable student context extracted from the contact teacher's simulation state.

The five pad forces are object-filtered simulation measurements. Real deployment
needs corresponding tactile/perception measurements; this is not a hardware
sensor adapter. No phalanx/palm force outside those five pads reaches a student.
"""

import math

import torch

PAD_BODIES = tuple(
    f"{finger}_elastomer" for finger in ("thumb", "index", "middle", "ring", "pinky")
)
CONTACT_BODIES = (
    "hand_C_MC",
    "thumb_MC",
    "thumb_PP",
    "thumb_DP",
    "thumb_elastomer",
    "index_MCP_VL",
    "index_PP",
    "index_MP",
    "index_DP",
    "index_elastomer",
    "middle_MCP_VL",
    "middle_PP",
    "middle_MP",
    "middle_DP",
    "middle_elastomer",
    "ring_MCP_VL",
    "ring_PP",
    "ring_MP",
    "ring_DP",
    "ring_elastomer",
    "pinky_MC",
    "pinky_MCP_VL",
    "pinky_PP",
    "pinky_MP",
    "pinky_DP",
    "pinky_elastomer",
)
STUDENT_CONTEXT_FIELDS = [
    "wrist_joint_position_velocity_12",
    "object_pose_in_palm_7",
    "object_velocity_world_6_clipped20",
    "log1p_object_pad_force_N_div3_5",
    "object_present_1",
]


def perturb_teacher_contact_forces(observation, std):
    """Training augmentation in log1p(force)/3 units; leave command/state intact."""
    if not math.isfinite(std) or std < 0:
        raise ValueError("contact feature noise must be finite and nonnegative")
    if observation.ndim != 2 or observation.shape[1] != 156:
        raise ValueError("requires shared156 teacher observations")
    if std == 0:
        return observation
    result = observation.clone()
    noise = torch.randn_like(observation[:, 113:139]) * std
    present = observation[:, 139:140] > 0.5
    result[:, 113:139] = torch.where(
        present, (observation[:, 113:139] + noise).clamp_min(0), observation[:, 113:139]
    )
    return result


def student_context(context, bodies=CONTACT_BODIES):
    """52 teacher fields -> 31 student fields, maintaining the pad finger order."""
    if context.ndim != 2 or context.shape[1] != 52:
        raise ValueError("contact teacher context requires (batch,52)")
    if len(bodies) != 26 or len(set(bodies)) != 26:
        raise ValueError("contact body order requires 26 distinct links")
    pad_indices = [25 + bodies.index(name) for name in PAD_BODIES]
    return torch.cat((context[:, :25], context[:, pad_indices], context[:, -1:]), dim=-1)
