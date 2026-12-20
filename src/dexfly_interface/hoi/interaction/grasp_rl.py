"""PPO fine-tuning for the existing seed/phase grasp student (no simulator imports)."""

import copy

import torch
from torch import nn
from torch.distributions import Normal

from .grasp_student import GraspStudent


def grasp_phases(tick, lengths, form_steps, release_steps):
    if tick < form_steps:
        return torch.zeros_like(lengths)
    return torch.where(
        tick < lengths - release_steps, torch.ones_like(lengths), torch.full_like(lengths, 2)
    )


def generalized_advantage(rewards, values, next_values, terminal, valid, gamma=0.99, lam=0.95):
    """Explicit per-transition bootstrap; padded finished environments contribute zero."""
    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        continuation = (~terminal[t]).to(rewards.dtype)
        delta = rewards[t] + gamma * next_values[t] * continuation - values[t]
        running = (delta + gamma * lam * continuation * running) * valid[t]
        advantages[t] = running
    return advantages, advantages + values


def grasp_reward(
    q,
    seed,
    open_q,
    object_pos,
    target_pos,
    object_quat,
    target_quat,
    initial_z,
    tip_force,
    phase,
    action,
    previous_action,
):
    """Dense grasp feedback; force is object-filtered per-tip 3D Newtons.

    No demonstration contact labels or reference joint trajectories are required.
    Terms are per control step; phase 0/1/2 is FORM/HOLD/RELEASE.
    """
    force = tip_force.norm(dim=-1)
    contact = (force > 0.5).sum(-1).clamp(max=2) / 2
    distance = (object_pos - target_pos).norm(dim=-1)
    cosine = (object_quat * target_quat).sum(-1).abs().clamp(0, 1)
    angle = 2 * torch.acos(cosine)
    position = torch.exp(-distance / 0.04)
    fine = (1 - distance / 0.03).clamp_min(0) * (1 - angle / (torch.pi / 6)).clamp_min(0)
    lift = ((object_pos[:, 2] - initial_z) / 0.02).clamp(0, 1)
    seed_score = torch.exp(-((q - seed).square().mean(-1)) / 0.25)
    opening = torch.exp(-((q - open_q).square().mean(-1)) / 0.1)
    release_free = (force <= 0.5).all(-1).float()
    excess = ((force - 20).clamp_min(0) / 20).square().mean(-1)
    smooth = (action - previous_action).square().mean(-1)
    # Lift is rewarded only with two contacts; a tossed object cannot earn it alone.
    grasp = 1.0 * contact + 0.25 * seed_score
    hold = 2.0 * contact + 4.0 * position + 2.0 * fine + 2.0 * lift * (contact == 1)
    release = 2.0 * opening + release_free
    reward = (
        torch.where(phase == 0, grasp, torch.where(phase == 1, hold, release))
        - 2.0 * excess
        - 0.05 * smooth
    )
    terms = {
        "reward": reward,
        "contact": contact,
        "position": position,
        "fine_pose": fine,
        "lift": lift,
        "excess_force": excess,
        "smooth": smooth,
        "release_free": release_free,
    }
    return reward, terms


class GraspPPO:
    def __init__(
        self,
        saved,
        critic_width,
        device="cpu",
        actor_lr=1e-5,
        critic_lr=3e-4,
        std=0.08,
        anchor_weight=0.1,
    ):
        self.saved = copy.deepcopy(saved)
        self.device = device
        self.student = GraspStudent(
            saved["action_scale"],
            saved["action_offset"],
            state_dim=saved["student_state_dict"]["state_mean"].numel(),
        ).to(device)
        if self.student.state_dim != 107:
            raise ValueError("Grasp RL currently expects the local-velocity 107D student")
        self.student.load_state_dict(saved["student_state_dict"])
        self.anchor = copy.deepcopy(self.student).eval().requires_grad_(False)
        self.critic = nn.Sequential(
            nn.LayerNorm(critic_width),
            nn.Linear(critic_width, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        ).to(device)
        self.log_std = nn.Parameter(
            torch.full((22,), float(torch.tensor(std).log()), device=device)
        )
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.student.parameters(), "lr": actor_lr},
                {"params": [self.log_std], "lr": actor_lr},
                {"params": self.critic.parameters(), "lr": critic_lr},
            ]
        )
        self.anchor_weight = anchor_weight
        self.updates = 0

    def distribution(self, h, seed, phase, kind):
        mean = self.student(h, seed, phase, kind)
        return Normal(mean, self.log_std.clamp(-5.0, -1.0).exp().expand_as(mean))

    @torch.no_grad()
    def act(self, h, seed, phase, kind, critic):
        distribution = self.distribution(h, seed, phase, kind)
        action = distribution.sample()
        return action, distribution.log_prob(action).sum(-1), self.critic(critic).squeeze(-1)

    def update(self, batch, epochs=4, batch_size=512):
        advantage, returns = generalized_advantage(
            batch["reward"], batch["value"], batch["next_value"], batch["terminal"], batch["valid"]
        )
        keep = batch["valid"].flatten().bool()
        if not keep.any():
            raise ValueError("Rollout has no active transitions")
        data = {k: v.flatten(0, 1)[keep] for k, v in batch.items()}
        advantage = advantage.flatten()[keep]
        returns = returns.flatten()[keep]
        advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6)
        logs = []
        for _ in range(epochs):
            for ids in torch.randperm(len(advantage), device=self.device).split(batch_size):
                args = [data[k][ids] for k in ("history", "seed", "phase", "kind")]
                distribution = self.distribution(*args)
                log_prob = distribution.log_prob(data["action"][ids]).sum(-1)
                log_ratio = log_prob - data["log_prob"][ids]
                ratio = log_ratio.exp()
                policy = -torch.minimum(
                    ratio * advantage[ids], ratio.clamp(0.8, 1.2) * advantage[ids]
                ).mean()
                value = (
                    0.5
                    * (self.critic(data["critic"][ids]).squeeze(-1) - returns[ids]).square().mean()
                )
                with torch.no_grad():
                    anchor = self.anchor(*args)
                imitation = (distribution.mean - anchor).square().mean()
                loss = policy + value + self.anchor_weight * imitation
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite grasp PPO loss")
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.student.parameters())
                    + list(self.critic.parameters())
                    + [self.log_std],
                    1.0,
                )
                self.optimizer.step()
                logs.append(
                    torch.stack(
                        (
                            policy.detach(),
                            value.detach(),
                            imitation.detach(),
                            ((ratio - 1) - log_ratio).mean().detach(),
                        )
                    )
                )
                # End further passes when behavior has moved too far this update.
                if logs[-1][-1] > 0.03:
                    break
            if logs[-1][-1] > 0.03:
                break
        self.updates += 1
        values = torch.stack(logs).mean(0).cpu().tolist()
        return dict(
            zip(("policy_loss", "value_loss", "anchor_mse", "approx_kl"), values, strict=False)
        )

    def save(self, folder, metadata):
        from pathlib import Path

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        saved = {
            **self.saved,
            "student_state_dict": self.student.state_dict(),
            "metadata": {**self.saved["metadata"], **metadata, "rl_updates": self.updates},
        }
        torch.save(saved, folder / "student.pt")
        torch.save(
            {
                "student": self.student.state_dict(),
                "anchor": self.anchor.state_dict(),
                "critic": self.critic.state_dict(),
                "log_std": self.log_std.detach(),
                "optimizer": self.optimizer.state_dict(),
                "updates": self.updates,
            },
            folder / "rl_state.pt",
        )

    def restore(self, path):
        data = torch.load(path, map_location=self.device, weights_only=False)
        self.student.load_state_dict(data["student"])
        self.anchor.load_state_dict(data["anchor"])
        self.critic.load_state_dict(data["critic"])
        self.log_std.data.copy_(data["log_std"])
        self.optimizer.load_state_dict(data["optimizer"])
        self.updates = data["updates"]
