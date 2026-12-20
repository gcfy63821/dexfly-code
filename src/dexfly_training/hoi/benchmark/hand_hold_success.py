"""Track the complete requested terminal hold, independent of advisory seeds."""

import torch


class TerminalHoldSuccess:
    def __init__(self, batch_size, device, hold_steps=30):
        if hold_steps < 1:
            raise ValueError("hold steps must be positive")
        self.hold_steps = hold_steps
        self.failed = torch.zeros(batch_size, device=device, dtype=torch.bool)
        self.seen = torch.zeros(batch_size, device=device, dtype=torch.long)
        self.last_step = torch.full_like(self.seen, -1)

    @torch.inference_mode()
    def reset(self, indices):
        self.failed[indices] = False
        self.seen[indices] = 0
        self.last_step[indices] = -1

    @torch.inference_mode()
    def update(self, step, lengths, joint_error, tip_error, joint_required):
        terminal = (step >= lengths - self.hold_steps) & (step < lengths)
        fresh = step != self.last_step
        satisfied = torch.where(joint_required, joint_error <= 0.1**2, tip_error <= 0.01**2)
        self.failed |= terminal & fresh & ~satisfied
        self.seen += (terminal & fresh).long()
        self.last_step.copy_(step)
        return (step == lengths - 1) & ~self.failed & (self.seen == self.hold_steps)

    def critic_features(self):
        return torch.stack((self.seen.float() / self.hold_steps, (~self.failed).float()), -1)
