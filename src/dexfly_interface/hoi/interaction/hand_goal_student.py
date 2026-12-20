"""Deployable hand-goal student; no object or absolute wrist state is consumed."""

from collections import deque

import numpy as np
import torch
from torch import nn


class HandGoalStudent(nn.Module):
    """Map eight measured local-hand frames and a specified pose to finger targets.

    Per-joint and per-finger masks describe active goal constraints. A missing
    field is unspecified, never a target of zero.
    """

    def __init__(self, action_scale, action_offset):
        super().__init__()
        self.register_buffer("action_scale", torch.as_tensor(action_scale, dtype=torch.float32))
        self.register_buffer("action_offset", torch.as_tensor(action_offset, dtype=torch.float32))
        self.register_buffer("state_mean", torch.zeros(107))
        self.register_buffer("state_scale", torch.ones(107))
        self.frame = nn.Sequential(nn.Linear(107, 128), nn.ELU())
        self.history = nn.GRU(128, 128, batch_first=True)
        self.goal = nn.Sequential(nn.Linear(22 + 15 + 22 + 5, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU())
        self.head = nn.Sequential(nn.Linear(192, 128), nn.ELU(), nn.Linear(128, 22), nn.Tanh())

    @torch.no_grad()
    def fit_statistics(self, history):
        if history.shape[-1] != 107:
            raise ValueError("Expected 107D deployable hand frame")
        flat = history.reshape(-1, 107)
        self.state_mean.copy_(flat.mean(0))
        self.state_scale.copy_(flat.std(0, unbiased=False).clamp_min(.01))
        self.state_mean[-5:] = 0
        self.state_scale[-5:] = 1

    def forward(self, history, goal_q, goal_tips_palm_m, joint_mask, tip_mask):
        if history.ndim != 3 or history.shape[1:] != (8, 107):
            raise ValueError("Expected [batch,8,107] hand history")
        batch = history.shape[0]
        if goal_q.shape != (batch, 22) or goal_tips_palm_m.shape != (batch, 5, 3):
            raise ValueError("Expected joint [batch,22] and palm-tip [batch,5,3] goals")
        if joint_mask.shape != (batch, 22) or tip_mask.shape != (batch, 5):
            raise ValueError("Expected joint [batch,22] and tip [batch,5] masks")
        if not torch.all((joint_mask.sum(-1) + tip_mask.sum(-1)) >= 1):
            raise ValueError("Each item needs at least one active pose constraint")
        if not all(torch.isfinite(x).all() for x in (history, goal_q, goal_tips_palm_m)):
            raise ValueError("Nonfinite student input")
        _, hidden = self.history(self.frame((history - self.state_mean) / self.state_scale))
        joint = ((goal_q - self.action_offset) / self.action_scale).clamp(-2, 2) * joint_mask
        tips = (goal_tips_palm_m.reshape(batch, 5, 3) / .1).clamp(-3, 3) * tip_mask[:, :, None]
        encoded = self.goal(torch.cat((joint, tips.reshape(batch, 15), joint_mask, tip_mask), -1))
        return self.head(torch.cat((hidden[-1], encoded), -1))


class HandGoalRuntime:
    """Causal 8-frame inference from an already calibrated 107D hand frame."""

    def __init__(self, checkpoint, device="cpu"):
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        self.metadata = saved["metadata"]
        self.model = HandGoalStudent(saved["action_scale"], saved["action_offset"]).to(device)
        self.model.load_state_dict(saved["student_state_dict"])
        self.model.eval()
        self.device = device
        self.frames = deque(maxlen=8)

    def reset(self):
        self.frames.clear()

    @torch.no_grad()
    def step(self, measured_frame, *, goal_q=None, goal_tips_palm_m=None,
             joint_mask=None, tip_mask=None):
        frame = np.asarray(measured_frame, dtype=np.float32)
        if frame.shape != (107,) or not np.isfinite(frame).all():
            raise ValueError("Expected finite 107D calibrated measured hand frame")
        if goal_q is None and goal_tips_palm_m is None:
            raise ValueError("Specify at least one hand pose goal")
        mode = self.metadata["goal_modality"]
        if (goal_q is not None and mode == "tips") or (goal_tips_palm_m is not None and mode == "joint"):
            raise ValueError(f"Checkpoint was trained for {mode} goals")
        q = np.zeros(22, dtype=np.float32) if goal_q is None else np.asarray(goal_q, dtype=np.float32)
        tips = (np.zeros((5, 3), dtype=np.float32) if goal_tips_palm_m is None
                else np.asarray(goal_tips_palm_m, dtype=np.float32))
        if q.shape != (22,) or tips.shape != (5, 3) or not np.isfinite(q).all() or not np.isfinite(tips).all():
            raise ValueError("Goal needs finite joint [22] radians and/or palm tips [5,3] metres")
        self.frames.append(frame.copy())
        history = np.stack([self.frames[0]] * (8 - len(self.frames)) + list(self.frames))
        jm = (np.full(22, goal_q is not None, np.float32) if joint_mask is None
              else np.asarray(joint_mask, dtype=np.float32))
        tm = (np.full(5, goal_tips_palm_m is not None, np.float32) if tip_mask is None
              else np.asarray(tip_mask, dtype=np.float32))
        if jm.shape != (22,) or tm.shape != (5,) or not np.isfinite(jm).all() or not np.isfinite(tm).all():
            raise ValueError("Goal masks need finite joint [22] and tip [5] values")
        if np.any((jm != 0) & (jm != 1)) or np.any((tm != 0) & (tm != 1)):
            raise ValueError("Goal masks must be binary")
        if ((goal_q is None and jm.any()) or (goal_tips_palm_m is None and tm.any())
                or not (jm.any() or tm.any())):
            raise ValueError("Active goal constraints require their corresponding goal values")
        to_tensor = lambda x: torch.as_tensor(x[None], dtype=torch.float32, device=self.device)
        action = self.model(to_tensor(history), to_tensor(q), to_tensor(tips),
                            to_tensor(jm), to_tensor(tm))[0]
        target = action * self.model.action_scale + self.model.action_offset
        return target.cpu().numpy()
