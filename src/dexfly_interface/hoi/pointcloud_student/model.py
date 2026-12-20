"""Release PointNet fusion + deployable hand feedback + binary command actor."""

import torch
from torch import nn

from .encoder import PointCloudEncoder

INPUT_KEYS = (
    "feedback",
    "command",
    "scene_pc",
    "scene_mask",
    "hand_pc",
    "tactile_pc",
    "tactile_force",
    "tactile_mask",
)


class PalmPointCloudStudent(nn.Module):
    def __init__(self, action_scale, action_offset, n_points=256):
        super().__init__()
        self.n_points = n_points
        self.register_buffer("action_scale", torch.as_tensor(action_scale).float())
        self.register_buffer("action_offset", torch.as_tensor(action_offset).float())
        self.encoder = PointCloudEncoder(
            n_scene=n_points, n_hand=11, n_tactile=25, tactile_feat_dim=3, output_dim=64
        )
        # Same ELU MLP shape as release PointCloudStudent, hand-only proprio input.
        self.actor = nn.Sequential(nn.LayerNorm(107), nn.Linear(107, 128), nn.ELU())
        self.control = nn.Sequential(
            nn.Linear(128 + 64 + 1, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 22),
        )

    def forward(self, obs):
        pc = self.encoder(*(obs[k] for k in INPUT_KEYS[2:]))
        return self.control(torch.cat((self.actor(obs["feedback"]), obs["command"], pc), -1))

    @torch.no_grad()
    def joint_targets(self, obs, lower, upper):
        action = self(obs).clamp(-1.0, 1.0)
        return (action * self.action_scale + self.action_offset).clamp(lower, upper)
