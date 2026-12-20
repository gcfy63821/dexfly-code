"""Composable targets; validity means an active input constraint, not a zero target."""

from dataclasses import dataclass

import torch

FIELDS = {
    "joint_target": 22,
    "joint_valid_mask": 22,
    "fingertip_target_xyz": 15,
    "fingertip_valid_mask": 5,
    "object_target_pose_wrist": 7,
    "object_valid_mask": 1,
    "object_state_wrist": 7,
    "object_state_valid": 1,
    "object_velocity_wrist": 6,
    "goal_time_offset_s": 1,
    "object_goal_type": 2,
    "phase_onehot": 4,
    "phase_valid": 1,
    "pattern_onehot": 7,
}
SLICES = {}
offset = 0
for name, width in FIELDS.items():
    SLICES[name] = slice(offset, offset + width)
    offset += width
GOAL_WIDTH = offset


def unpack(vector):
    if vector.shape[-1] != GOAL_WIDTH:
        raise ValueError("Wrong v1 goal width")
    return {name: vector[..., slot] for name, slot in SLICES.items()}


@dataclass
class GoalBatch:
    joint_target: torch.Tensor
    joint_valid_mask: torch.Tensor
    fingertip_target_xyz: torch.Tensor
    fingertip_valid_mask: torch.Tensor
    object_target_pose_wrist: torch.Tensor
    object_valid_mask: torch.Tensor
    object_state_wrist: torch.Tensor
    object_state_valid: torch.Tensor
    object_velocity_wrist: torch.Tensor
    goal_time_offset_s: torch.Tensor
    object_goal_type: torch.Tensor
    phase_onehot: torch.Tensor
    phase_valid: torch.Tensor
    pattern_onehot: torch.Tensor

    def pack(self):
        n = len(self.joint_target)
        values = {}
        for name, width in FIELDS.items():
            value = getattr(self, name).reshape(n, -1)
            if value.shape != (n, width):
                raise ValueError(f"{name}: expected {n}x{width}")
            if (
                name
                in [
                    "joint_valid_mask",
                    "fingertip_valid_mask",
                    "object_valid_mask",
                    "object_state_valid",
                    "phase_valid",
                ]
                and value.dtype != torch.bool
            ):
                raise ValueError(f"{name} must be boolean")
            values[name] = value
        masks = {
            "joint_target": values["joint_valid_mask"],
            "fingertip_target_xyz": values["fingertip_valid_mask"].repeat_interleave(3, -1),
            "object_target_pose_wrist": values["object_valid_mask"],
            "object_state_wrist": values["object_state_valid"],
            "object_velocity_wrist": values["object_state_valid"],
            "phase_onehot": values["phase_valid"],
        }
        for name, mask in masks.items():
            values[name] = torch.where(mask, values[name], 0.0)
        for name, mask in [
            ("object_target_pose_wrist", values["object_valid_mask"]),
            ("object_state_wrist", values["object_state_valid"]),
        ]:
            norm = values[name][:, 3:].norm(dim=-1)
            if bool(((norm - 1).abs()[mask[:, 0]] > 1e-3).any()):
                raise ValueError("Object quaternion must be unit xyzw")
        packed = torch.cat([values[name].to(self.joint_target.dtype) for name in FIELDS], -1)
        if not torch.isfinite(packed).all():
            raise ValueError("Nonfinite active goal fields")
        return packed
