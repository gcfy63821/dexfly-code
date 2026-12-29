"""Tracking SAPG: conditioned shared networks, follower PPO and leader off-policy updates.

Uses Tracking GAE for on-policy samples; one-step leader TD for transferred samples.
This is an RSL-RL adaptation, not the original rl_games training configuration.
"""

import torch
from dexfly_training.checkpoint_io import upgrade_teacher_metadata
from torch import nn
from torch.distributions import Normal

from .tracking_policy import TrackingActorCritic, TrackingOnPolicyRunner
from .tracking_ppo import TrackingPPO

GROUP = "sapg_group"
AUX = ("sapg_leader_logp", "sapg_leader_value", "sapg_leader_target")


def transfer_surrogate(new_logp, old_leader_logp, behavior_logp, advantage, clip):
    """SAPG Eq. 5: clipping around old-leader / behavior, not around one."""
    ratio = (new_logp - behavior_logp).exp()
    center = (old_leader_logp - behavior_logp).exp()
    clipped = torch.maximum(torch.minimum(ratio, center * (1 + clip)), center * (1 - clip))
    return -torch.minimum(ratio * advantage, clipped * advantage).mean()


class ConditionedMLP(nn.Sequential):
    """Keep original numeric parameter keys and condition the first hidden layer."""

    def __init__(self, original, groups, embedding_width):
        super().__init__(*list(original.children()))
        self.embedding = nn.Embedding(groups, embedding_width)
        self.projection = nn.Linear(embedding_width, original[0].out_features, bias=False)
        nn.init.zeros_(self.projection.weight)
        self.group_ids = None
        self.original_layers = len(original)

    def forward(self, x):
        ids = self.group_ids
        if ids is None:
            ids = torch.zeros(x.shape[0], device=x.device, dtype=torch.long)
        x = self[0](x) + self.projection(self.embedding(ids))
        for i in range(1, self.original_layers):
            x = self[i](x)
        return x


class TrackingSAPGPolicy(TrackingActorCritic):
    def __init__(self, *args, sapg, **kwargs):
        super().__init__(*args, **kwargs)
        self.sapg = dict(sapg)
        self.groups = int(sapg.get("groups", 4))
        if self.groups < 2:
            raise ValueError("SAPG needs at least leader and one follower")
        width = int(sapg.get("embedding_width", 32))
        self.actor.control = ConditionedMLP(self.actor.control, self.groups, width)
        self.critic = ConditionedMLP(self.critic, self.groups, width)
        self.group_log_std = nn.Parameter(
            torch.zeros(
                self.groups, self.actor.control[self.actor.control.original_layers - 1].out_features
            )
        )
        self._actor_groups = None

    def ids(self, obs):
        if GROUP in obs:
            return obs[GROUP].squeeze(-1).long()
        return torch.zeros(
            obs.batch_size[0],
            device=self.std.device if self.noise_std_type == "scalar" else self.log_std.device,
            dtype=torch.long,
        )

    def act(self, obs, **kwargs):
        self._actor_groups = self.ids(obs)
        self.actor.control.group_ids = self._actor_groups
        return super().act(obs, **kwargs)

    def act_inference(self, obs):
        self.actor.control.group_ids = self.ids(obs)
        return super().act_inference(obs)

    def update_distribution(self, obs):
        mean = self.actor(obs)
        base = self.std if self.noise_std_type == "scalar" else self.log_std.exp()
        std = base * self.group_log_std[self._actor_groups].exp()
        self.distribution = Normal(mean, std)

    def evaluate(self, obs, **kwargs):
        self.critic.group_ids = self.ids(obs)
        return super().evaluate(obs, **kwargs)

    def actor_parameters(self):
        yield from super().actor_parameters()
        yield self.group_log_std

    def load_teacher(self, state):
        # Only explicitly introduced SAPG parameters may be absent.
        own = self.state_dict()
        added = set(own) - set(state)
        expected = {
            "group_log_std",
            "actor.control.embedding.weight",
            "actor.control.projection.weight",
            "critic.embedding.weight",
            "critic.projection.weight",
        }
        if added != expected or set(state) - set(own):
            raise ValueError(f"Unexpected teacher parameter mismatch: {added}")
        own.update(state)
        self.load_state_dict(own)


def with_group(obs, ids):
    out = obs.clone(False)
    out[GROUP] = ids.reshape(-1, 1)
    return out


class TrackingSAPG(TrackingPPO):
    def __init__(self, *args, sapg, **kwargs):
        super().__init__(*args, **kwargs)
        if self.is_multi_gpu:
            raise ValueError(
                "Initial SAPG implementation is single-GPU; environment groups share one GPU"
            )
        self.sapg = dict(sapg)
        self.entropy_step = float(sapg.get("entropy_step", 0.002))
        self.off_policy_weight = float(sapg.get("off_policy_weight", 1.0))

    def init_storage(self, training_type, num_envs, num_steps, obs, action_shape):
        if num_envs % self.policy.groups:
            raise ValueError("Environment count must divide evenly into SAPG groups")
        # Interleaving avoids partitioning the fixed asset list into dataset-specific policies.
        self.group_ids = torch.arange(num_envs, device=self.device) % self.policy.groups
        sample = with_group(obs, self.group_ids)
        for key in AUX:
            sample[key] = torch.zeros(num_envs, 1, device=self.device)
        super().init_storage(training_type, num_envs, num_steps, sample, action_shape)

    def act(self, obs):
        tagged = with_group(obs, self.group_ids)
        action = super().act(tagged)
        leader = with_group(obs, torch.zeros_like(self.group_ids))
        self.policy.act(leader)
        tagged[AUX[0]] = self.policy.get_actions_log_prob(action).detach().unsqueeze(-1)
        tagged[AUX[1]] = self.policy.evaluate(leader).detach()
        tagged[AUX[2]] = torch.zeros_like(tagged[AUX[1]])
        return action

    def process_env_step(self, obs, rewards, dones, extras):
        tagged = self.transition.observations
        next_leader = with_group(obs, torch.zeros_like(self.group_ids))
        next_value = self.policy.evaluate(next_leader).detach().squeeze(-1)
        # Match RSL's timeout convention: bootstrap old V on time-limit resets,
        # never bootstrap from the next episode's reset observation.
        timeout = extras.get("time_outs", torch.zeros_like(dones)).to(next_value.dtype)
        target = rewards + self.gamma * (
            next_value * (~dones.bool()) + tagged[AUX[1]].squeeze(-1) * timeout
        )
        tagged[AUX[2]] = target.detach().unsqueeze(-1)
        return super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs):
        last = self.policy.evaluate(with_group(obs, self.group_ids)).detach()
        self.storage.compute_returns(last, self.gamma, self.lam, normalize_advantage=False)
        # Normalize within each policy, not across different value distributions.
        for group in range(self.policy.groups):
            mask = self.group_ids == group
            a = self.storage.advantages[:, mask]
            self.storage.advantages[:, mask] = (a - a.mean()) / a.std(unbiased=False).clamp_min(
                1e-8
            )

    def update(self):
        norm = self.policy.release_value_normalizer
        norm.update(self.storage.returns.flatten(0, 1))
        self.storage.returns.copy_(norm(self.storage.returns))
        self.storage.values.copy_(norm(self.storage.values))
        self.policy.release_normalized_value = True
        try:
            return self._update_sapg(norm)
        finally:
            self.policy.release_normalized_value = False

    def _update_sapg(self, norm):
        totals = {}
        batches = 0
        flat = self.storage.observations.flatten(0, 1)
        off_adv = flat[AUX[2]] - flat[AUX[1]]
        follower = flat[GROUP].squeeze(-1) != 0
        scale = off_adv[follower].std(unbiased=False).clamp_min(1e-8)
        center = off_adv[follower].mean()
        generator = self.storage.mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs
        )
        first = True
        for obs, actions, old_value, adv, ret, old_lp, old_mu, old_std, _, _ in generator:
            ids = self.policy.ids(obs)
            self.policy.act(obs)
            logp = self.policy.get_actions_log_prob(actions)
            mu, std, entropy = self.policy.action_mean, self.policy.action_std, self.policy.entropy
            value = self.policy.evaluate(obs)
            rec, _ = self.policy.actor.reconstruction(None, reuse_actor_forward=True)
            if first:
                delta = (logp.detach() - old_lp.squeeze(-1)).abs().max()
                if delta > 0.01 or (mu.detach() - old_mu).abs().max() > 1e-4:
                    raise RuntimeError(
                        f"SAPG behavior distribution changed before update: {delta.item()}"
                    )
                first = False
            kl = (
                (
                    torch.log(std / old_std + 1e-5)
                    + (old_std.square() + (old_mu - mu).square()) / (2 * std.square())
                    - 0.5
                )
                .sum(-1)
                .mean()
                .detach()
            )
            if self.schedule == "adaptive" and self.desired_kl:
                if kl > 2 * self.desired_kl:
                    self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                elif 0 < kl < self.desired_kl / 2:
                    self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                for pg in self.optimizer.param_groups + self.critic_optimizer.param_groups:
                    pg["lr"] = self.learning_rate
            ratio = (logp - old_lp.squeeze(-1)).exp()
            advantage = adv.squeeze(-1)
            on_loss = -torch.minimum(
                ratio * advantage, ratio.clamp(1 - self.clip_param, 1 + self.clip_param) * advantage
            ).mean()
            value_loss = (value - ret).square()
            if self.use_clipped_value_loss:
                clipped = old_value + (value - old_value).clamp(-self.clip_param, self.clip_param)
                value_loss = torch.maximum(value_loss, (clipped - ret).square())
            value_loss = value_loss.mean()
            bounds = (mu.abs() - 1.1).clamp_min(0).square().sum(-1).mean()
            entropy_loss = (entropy * ids.to(entropy.dtype) * self.entropy_step).mean()
            # Exactly as many follower examples as leader examples in this batch.
            available = (ids != 0).nonzero().flatten()
            count = int((ids == 0).sum())
            off_loss = on_loss.new_zeros(())
            off_value = on_loss.new_zeros(())
            if count and available.numel():
                select = available[torch.randint(available.numel(), (count,), device=self.device)]
                other = obs[select]
                lead = with_group(other, torch.zeros(count, device=self.device, dtype=torch.long))
                self.policy.act(lead)
                lp = self.policy.get_actions_log_prob(actions[select])
                a = ((other[AUX[2]] - other[AUX[1]] - center) / scale).squeeze(-1)
                off_loss = transfer_surrogate(
                    lp, other[AUX[0]].squeeze(-1), old_lp[select].squeeze(-1), a, self.clip_param
                )
                off_value = (self.policy.evaluate(lead) - norm(other[AUX[2]])).square().mean()
                off_bounds = (
                    (self.policy.action_mean.abs() - 1.1).clamp_min(0).square().sum(-1).mean()
                )
                weight = count / actions.shape[0] * self.off_policy_weight
            else:
                weight = 0.0
                off_bounds = on_loss.new_zeros(())
            loss = (
                on_loss
                - entropy_loss
                + self.value_loss_coef * value_loss
                + self.bounds_loss_coef * bounds
                + self.policy.reconstruction_weight * rec
                + weight
                * (off_loss + self.value_loss_coef * off_value + self.bounds_loss_coef * off_bounds)
            )
            self.optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor_parameters, self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic_parameters, self.max_grad_norm)
            self.optimizer.step()
            self.critic_optimizer.step()
            for key, val in dict(
                value_function=value_loss,
                surrogate=on_loss,
                entropy=entropy.mean(),
                bounds=bounds,
                sapg_transfer_loss=off_loss,
                sapg_transfer_value=off_value,
                tracking_reconstruction=rec,
                kl=kl,
            ).items():
                totals[key] = totals.get(key, 0.0) + float(val.detach())
            batches += 1
        self.policy.finish_normalization(flat)
        self.storage.clear()
        return {k: v / batches for k, v in totals.items()}


class TrackingSAPGRunner(TrackingOnPolicyRunner):
    def _construct_algorithm(self, obs):
        torch.set_float32_matmul_precision("highest")
        p = dict(self.policy_cfg)
        p.pop("class_name", None)
        a = dict(self.alg_cfg)
        a.pop("class_name", None)
        sapg = self.cfg["sapg"]
        model = TrackingSAPGPolicy(
            obs, self.cfg["obs_groups"], self.env.num_actions, sapg=sapg, **p
        ).to(self.device)
        alg = TrackingSAPG(model, sapg=sapg, device=self.device, multi_gpu_cfg=self.multi_gpu_cfg, **a)
        alg.init_storage(
            "rl", self.env.num_envs, self.num_steps_per_env, obs, [self.env.num_actions]
        )
        return alg

    def save(self, path, infos=None):
        super().save(path, infos)
        data = torch.load(path, map_location=self.device, weights_only=False)
        data["sapg_config"] = self.cfg["sapg"]
        torch.save(data, path)

    def load(self, path, load_optimizer=True, map_location=None):
        data = torch.load(path, map_location=map_location or self.device, weights_only=False)
        upgrade_teacher_metadata(data)
        if data.get("sapg_config") is not None:
            if data["sapg_config"] != self.cfg["sapg"]:
                raise ValueError("SAPG configuration differs")
            return super().load(path, load_optimizer, map_location)
        if data.get("tracking_config") != self.policy_cfg["tracking"]:
            raise ValueError("Teacher Tracking configuration differs")
        self.alg.policy.load_teacher(data["model_state_dict"])
        self.current_learning_iteration = data["iter"] + 1
        print(
            "[SAPG] All groups initialized from teacher; new actor/critic optimizers. Leader is group 0.",
            flush=True,
        )
        return data.get("infos")
