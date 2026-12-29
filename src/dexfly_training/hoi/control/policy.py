"""RSL-RL PPO integration; the optimization algorithm remains unchanged."""

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic
from rsl_rl.networks.normalization import EmpiricalNormalization
from rsl_rl.runners import OnPolicyRunner
from torch import nn

from .encoders import StructuredNetwork
from .schema import GOAL_WIDTH


class StateNormalization(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.stats = EmpiricalNormalization(width)

    def forward(self, obs):
        return torch.cat((self.stats(obs[..., : self.width]), obs[..., self.width :]), -1)

    def update(self, obs):
        self.stats.update(obs[..., : self.width])


class V1ActorCritic(ActorCritic):
    def __init__(self, obs, obs_groups, num_actions, **kwargs):
        release_normalization = kwargs.pop("release_normalization", False)
        if num_actions not in (22, 28):
            raise ValueError("Expected 22 finger actions or 22+6 wrist actions")
        # Global normalization would corrupt explicit binary masks; normalize state inside its encoder.
        kwargs.update(actor_obs_normalization=False, critic_obs_normalization=False)
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        actor_width = sum(obs[k].shape[-1] for k in obs_groups["policy"])
        critic_width = sum(obs[k].shape[-1] for k in obs_groups["critic"])
        self.actor = StructuredNetwork(actor_width - GOAL_WIDTH, num_actions)
        self.critic = StructuredNetwork(critic_width - GOAL_WIDTH, 1)
        if release_normalization:
            self.actor_obs_normalization = True
            self.critic_obs_normalization = True
            self.actor_obs_normalizer = StateNormalization(actor_width - GOAL_WIDTH)
            self.critic_obs_normalizer = StateNormalization(critic_width - GOAL_WIDTH)
            self.release_value_normalizer = EmpiricalNormalization(1)
        self.release_normalized_value = False

    def evaluate(self, obs, **kwargs):
        value = super().evaluate(obs, **kwargs)
        if hasattr(self, "release_value_normalizer") and not self.release_normalized_value:
            value = self.release_value_normalizer.inverse(value)
        return value


class V1OnPolicyRunner(OnPolicyRunner):
    def _construct_algorithm(self, obs):
        policy = dict(self.policy_cfg)
        policy.pop("class_name", None)
        algorithm = dict(self.alg_cfg)
        algorithm.pop("class_name", None)
        model = V1ActorCritic(obs, self.cfg["obs_groups"], self.env.num_actions, **policy).to(
            self.device
        )
        if "bounds_loss_coef" in algorithm:
            from .release_ppo import ReleasePPO

            optimizer = ReleasePPO(
                model, device=self.device, multi_gpu_cfg=self.multi_gpu_cfg, **algorithm
            )
        else:
            optimizer = PPO(
                model, device=self.device, multi_gpu_cfg=self.multi_gpu_cfg, **algorithm
            )
        optimizer.init_storage(
            "rl", self.env.num_envs, self.num_steps_per_env, obs, [self.env.num_actions]
        )
        return optimizer
