"""Independent hand-goal adapters for the existing online DAgger student."""
import torch
from torch import nn

from dexfly_interface.hoi.interaction.hand_goal_student import HandGoalStudent
from dexfly_interface.hoi.benchmark.hand_fk import HandFK

ARMS = ("s1_masked_joint", "s3_masked_tip", "s4_temporal_joint", "s5_masked_temporal_joint")
TIME_OFFSETS = (0., .1, .2, .4)
FINGER_JOINTS = ((0, 1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
                 (13, 14, 15, 16), (17, 18, 19, 20, 21))


def finger_to_joint_mask(finger_mask):
    if finger_mask.ndim != 2 or finger_mask.shape[1] != 5:
        raise ValueError("Expected [batch,5] finger mask")
    joint = finger_mask.new_zeros((len(finger_mask), 22))
    for finger, ids in enumerate(FINGER_JOINTS):
        joint[:, ids] = finger_mask[:, finger, None]
    return joint


def sample_finger_mask(count, seed, device):
    """One fixed mask per rollout; 30% full hand, remaining 1–4 fingers."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    result = torch.zeros(count, 5)
    for i in range(count):
        n = 5 if torch.rand((), generator=generator).item() < .30 else int(torch.randint(1, 5, (), generator=generator))
        result[i, torch.randperm(5, generator=generator)[:n]] = 1.
    return result.to(device)


def temporal_reference(cmd):
    """Explicit hand-control reference at 0, .1, .2, .4 s, terminal padded."""
    offsets = torch.as_tensor([round(t / cmd.dt) for t in TIME_OFFSETS], device=cmd.device)
    indices = torch.minimum(cmd.time_step[:, None] + offsets[None],
                            cmd.valid_steps[cmd.env_episode, None] - 1)
    return cmd.ref_hand_ctrl[cmd.env_episode[:, None], indices]


class IndependentGoalStudent(nn.Module):
    def __init__(self, action_scale, action_offset, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.base = HandGoalStudent(action_scale, action_offset)
        self._fk = None
        if "temporal" in arm:
            self.temporal = nn.Sequential(nn.Linear(4 * 22 * 2 + 4, 128), nn.ELU(),
                                          nn.Linear(128, 64), nn.ELU())

    def load_hand_goal(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        self.base.load_state_dict(saved["student_state_dict"])

    def forward(self, history, goal_q, finger_mask, temporal_q=None):
        batch = len(history)
        if goal_q.shape != (batch, 22) or finger_mask.shape != (batch, 5):
            raise ValueError("Goal shape differs from batch")
        if not ((finger_mask == 0) | (finger_mask == 1)).all() or (finger_mask.sum(-1) < 1).any():
            raise ValueError("Invalid finger mask")
        base = self.base
        jm = finger_to_joint_mask(finger_mask)
        if self.arm == "s1_masked_joint":
            return base(history, goal_q * jm, torch.zeros(batch, 5, 3, device=history.device),
                        jm, torch.zeros_like(finger_mask))
        if self.arm == "s3_masked_tip":
            if self._fk is None or self._fk.device != history.device:
                self._fk = HandFK(device=history.device)
            tips = self._fk(goal_q)
            return base(history, torch.zeros_like(goal_q), tips * finger_mask[:, :, None],
                        torch.zeros_like(jm), finger_mask)
        if temporal_q is None or temporal_q.shape != (batch, 4, 22):
            raise ValueError("Temporal goal needs [batch,4,22] explicit reference targets")
        if not torch.isfinite(temporal_q).all():
            raise ValueError("Nonfinite temporal reference")
        _, hidden = base.history(base.frame((history - base.state_mean) / base.state_scale))
        mask = jm[:, None].expand(-1, 4, -1)
        values = ((temporal_q - base.action_offset) / base.action_scale).clamp(-2, 2) * mask
        times = history.new_tensor(TIME_OFFSETS)[None].expand(batch, -1)
        encoded = self.temporal(torch.cat((values.flatten(1), mask.flatten(1), times), -1))
        return base.head(torch.cat((hidden[-1], encoded), -1))
