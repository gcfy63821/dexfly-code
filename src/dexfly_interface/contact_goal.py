"""Contact-state and true contact-position goal student variants."""
import torch
from torch import nn

from dexfly_interface.hoi.interaction.hand_goal_student import HandGoalStudent

ARMS = ("s6_contact_state", "s7_contact_position", "s8_temporal_contact")
TIME_OFFSETS = (0., .1, .2, .4)


def gather_contact_goal(bank, command, arm, finger_mask):
    if arm not in ARMS:
        raise ValueError(arm)
    device = command.device
    offset = torch.tensor([round(t / command.dt) for t in TIME_OFFSETS], device=device)
    if arm == "s8_temporal_contact":
        indices = torch.minimum(command.time_step[:, None] + offset[None],
                                command.valid_steps[command.env_episode, None] - 1)
    else:
        indices = command.time_step[:, None]
    episode = torch.arange(len(finger_mask), device=device)[:, None]
    state = bank["state"][episode, indices].float()
    position = bank["pos"][episode, indices]
    point_mask = bank["pos_mask"][episode, indices].float()
    mask = finger_mask[:, None].expand_as(state)
    state *= mask
    point_mask *= mask
    position *= point_mask[..., None]
    return state, mask, position, point_mask


class ContactGoalStudent(nn.Module):
    def __init__(self, action_scale, action_offset, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.base = HandGoalStudent(action_scale, action_offset)
        width = {"s6_contact_state": 10, "s7_contact_position": 30,
                 "s8_temporal_contact": 4 * 30 + 4}[arm]
        self.goal_encoder = nn.Sequential(nn.Linear(width, 128), nn.ELU(),
                                          nn.Linear(128, 64), nn.ELU())

    def load_hand_goal(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        self.base.load_state_dict(saved["student_state_dict"])

    def forward(self, history, state, mask, position, pos_mask):
        n = len(history)
        k = 4 if self.arm == "s8_temporal_contact" else 1
        if (state.shape != (n, k, 5) or mask.shape != state.shape or
                position.shape != (n, k, 5, 3) or pos_mask.shape != state.shape):
            raise ValueError("Contact goal dimensions differ")
        if not all(torch.isfinite(x).all() for x in (state, mask, position, pos_mask)):
            raise ValueError("Nonfinite contact goal")
        if not (((state == 0) | (state == 1)).all() and ((mask == 0) | (mask == 1)).all()
                and ((pos_mask == 0) | (pos_mask == 1)).all()):
            raise ValueError("Contact goal masks and states must be binary")
        if (pos_mask > state).any() or (state > mask).any():
            raise ValueError("Position target requires a specified desired contact")
        base = self.base
        _, hidden = base.history(base.frame((history - base.state_mean) / base.state_scale))
        components = [state.flatten(1), mask.flatten(1)]
        if self.arm != "s6_contact_state":
            components += [(position * pos_mask[..., None] / .1).flatten(1), pos_mask.flatten(1)]
        if k == 4:
            components.append(history.new_tensor(TIME_OFFSETS)[None].expand(n, -1))
        encoded = self.goal_encoder(torch.cat(components, -1))
        return base.head(torch.cat((hidden[-1], encoded), -1))
