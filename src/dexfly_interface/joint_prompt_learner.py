"""Finite-episode PPO: only student-controlled frames receive policy gradients."""

import torch
from torch import nn

from dexfly_interface.hoi.interaction.cluster_mixed_ppo import ClusterMixedPPO
from dexfly_interface.hoi.interaction.grasp_rl import generalized_advantage


def episode_returns(batch):
    # The fixed-PD challenge belongs to the same finite task. No reward discount
    # between choosing targets and observing whether those targets retain grasp.
    next_value = torch.cat((batch["value"][1:], torch.zeros_like(batch["value"][:1])), 0)
    return generalized_advantage(
        batch["reward"],
        batch["value"],
        next_value,
        batch["terminal"],
        batch["valid"],
        gamma=1.0,
        lam=1.0,
    )


def stable_reward(contact_N, tip_force_N, height, frozen, raw, previous_raw):
    two = (contact_N >= 0.5).sum(-1) >= 2
    retained = two & (height >= 0.02)
    excessive = ((tip_force_N.norm(dim=-1) - 20).clamp_min(0) / 20).square().mean(-1)
    smooth = (raw - previous_raw).square().mean(-1)
    # Per-second rewards, no reference/joint/object pose tracking. Height uses
    # the measured freeze height for the challenge, reset height beforehand.
    reward = (
        two.float()
        + frozen * (4.0 * retained + 2.0 * two * (height / 0.02).clamp(0, 1))
        - 2.0 * excessive
        - 0.02 * smooth
    ) / 30.0
    return reward, retained, excessive


class StablePPO(ClusterMixedPPO):
    def restore_rl(self, folder):
        """Restore PPO state after loading that folder's student checkpoint."""
        from pathlib import Path

        state = torch.load(
            Path(folder) / "rl_state.pt", map_location=self.device, weights_only=False
        )
        self.critic.load_state_dict(state["critic"])
        with torch.no_grad():
            self.log_std.copy_(state["log_std"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = int(state["updates"])

    def update_episode(self, batch, critic_only=False, epochs=3, batch_size=512):
        advantages, returns = episode_returns(batch)
        valid = batch["valid"].bool()
        policy_valid = valid & batch["policy_valid"].bool()
        if not policy_valid.any():
            raise ValueError("No student-controlled transitions")
        actor = {
            k: v[policy_valid] for k, v in batch.items() if k in ("history", "action", "log_prob")
        }
        advantage = advantages[policy_valid]
        advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6)
        critic, targets = batch["critic"][valid], returns[valid]
        value_losses, policy_metrics = [], []
        for _ in range(epochs):
            for ids in torch.randperm(len(targets), device=self.device).split(batch_size * 2):
                loss = 0.5 * (self.critic(critic[ids]).squeeze(-1) - targets[ids]).square().mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite value loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.optimizer.step()
                value_losses.append(float(loss.detach()))
        if not critic_only:
            for _ in range(epochs):
                stop = False
                for ids in torch.randperm(len(advantage), device=self.device).split(batch_size):
                    dist = self.distribution(actor["history"][ids])
                    logprob = dist.log_prob(actor["action"][ids]).sum(-1)
                    logratio = logprob - actor["log_prob"][ids]
                    ratio = logratio.exp()
                    loss = -torch.minimum(
                        ratio * advantage[ids], ratio.clamp(0.8, 1.2) * advantage[ids]
                    ).mean()
                    loss = loss + 0.002 * logprob.mean()
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite actor loss")
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
                    nn.utils.clip_grad_norm_([self.log_std], 1.0)
                    self.optimizer.step()
                    kl = float(((ratio - 1.0) - logratio).mean().detach())
                    policy_metrics.append(
                        (float(loss.detach()), kl, float(((ratio - 1).abs() > 0.2).float().mean()))
                    )
                    # Existing optimizer-epoch KL limit, not a whole-run stop.
                    if kl > 0.03:
                        stop = True
                        break
                if stop:
                    break
        self.updates += 1

        def mean(x):
            return sum(x) / max(len(x), 1)

        return dict(
            update=self.updates,
            value_loss=mean(value_losses),
            policy_loss=mean([x[0] for x in policy_metrics]),
            approx_kl=mean([x[1] for x in policy_metrics]),
            clip_fraction=mean([x[2] for x in policy_metrics]),
            latent_std=float(self.log_std.clamp(-5.0, -1.0).exp().mean().detach()),
            actor_lr=self.optimizer.param_groups[0]["lr"],
            critic_lr=self.optimizer.param_groups[2]["lr"],
            actor_optimizer_steps=len(policy_metrics),
            critic_optimizer_steps=len(value_losses),
            policy_transitions=int(policy_valid.sum()),
            value_transitions=int(valid.sum()),
            mean_return=float(returns[policy_valid].mean()),
            critic_only=critic_only,
        )
