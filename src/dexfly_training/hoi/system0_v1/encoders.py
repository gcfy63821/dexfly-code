"""Small explicitly masked MLP goal encoders and a shared finger action head."""

import torch
from torch import nn

from .schema import GOAL_WIDTH, unpack


def mlp(input_width, hidden, output_width):
    widths = [input_width, *hidden, output_width]
    layers = []
    for i, (a, b) in enumerate(zip(widths, widths[1:], strict=False)):
        layers.append(nn.Linear(a, b))
        if i < len(widths) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class JointGoalEncoder(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.network = mlp(44, [64], width)

    def forward(self, target, mask):
        valid = mask.bool()
        safe = torch.where(valid, target, 0.0)
        return self.network(torch.cat((safe, mask.float()), -1)) * valid.any(-1, keepdim=True)


class TipGoalEncoder(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.network = mlp(20, [64], width)

    def forward(self, target, mask):
        valid = mask.bool()
        safe = torch.where(valid.repeat_interleave(3, -1), target, 0.0)
        return self.network(torch.cat((safe, mask.float()), -1)) * valid.any(-1, keepdim=True)


class ObjectGoalEncoder(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.network = mlp(22, [64], width)

    def forward(self, target, current, velocity, valid, state_valid):
        active = valid.bool() & state_valid.bool()
        safe = [torch.where(active, v, 0.0) for v in (target, current, velocity)]
        return self.network(torch.cat((*safe, valid.float(), state_valid.float()), -1)) * active


class GoalEncoder(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.joint = JointGoalEncoder(width)
        self.tip = TipGoalEncoder(width)
        self.object = ObjectGoalEncoder(width)

    def forward(self, vector):
        g = unpack(vector)
        extras = torch.cat(
            (
                g["goal_time_offset_s"],
                g["object_goal_type"],
                torch.where(g["phase_valid"].bool(), g["phase_onehot"], 0.0),
                g["phase_valid"],
                g["pattern_onehot"],
            ),
            -1,
        )
        return torch.cat(
            (
                self.joint(g["joint_target"], g["joint_valid_mask"]),
                self.tip(g["fingertip_target_xyz"], g["fingertip_valid_mask"]),
                self.object(
                    g["object_target_pose_wrist"],
                    g["object_state_wrist"],
                    g["object_velocity_wrist"],
                    g["object_valid_mask"],
                    g["object_state_valid"],
                ),
                extras,
            ),
            -1,
        )


class StructuredNetwork(nn.Module):
    def __init__(self, state_width, output_width, goal_width=32):
        super().__init__()
        self.state_width = state_width
        self.state = nn.Sequential(nn.LayerNorm(state_width), mlp(state_width, [256], 128))
        self.goals = GoalEncoder(goal_width)
        self.fusion = mlp(128 + goal_width * 3 + 15, [256, 128], output_width)

    def forward(self, obs):
        if obs.shape[-1] != self.state_width + GOAL_WIDTH:
            raise ValueError("Observation layout differs from v1 config")
        return self.fusion(
            torch.cat(
                (
                    self.state(obs[..., : self.state_width]),
                    self.goals(obs[..., self.state_width :]),
                ),
                -1,
            )
        )
