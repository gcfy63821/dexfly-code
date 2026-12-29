# Copyright (c) 2021-2025, ETH Zurich and NVIDIA Corporation. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# PPO update adapted from the installed RSL-RL implementation, with DEXX bounds loss.

import torch
from torch import nn

from .release_ppo import ReleasePPO
from .tracking_distributed import normalize_advantages, update_normalization


class TrackingPPO(ReleasePPO):
    def __init__(self, *args, freeze_actor_updates=0, min_learning_rate=1e-5, **kwargs):
        super().__init__(*args, **kwargs)
        self.freeze_actor_updates = int(freeze_actor_updates)
        self.min_learning_rate = float(min_learning_rate)
        if not 0 < self.min_learning_rate <= 1e-2:
            raise ValueError("min_learning_rate must be positive and at most 1e-2")
        self.completed_updates = 0
        self.actor_warmup_learning_rate = float(self.learning_rate)
        if self.rnd or self.symmetry:
            raise ValueError("Tracking V1 PPO does not enable RND or symmetry")
        self.actor_parameters = list(self.policy.actor_parameters())
        self.critic_parameters = list(self.policy.critic.parameters())
        assert not (
            {id(p) for p in self.actor_parameters} & {id(p) for p in self.critic_parameters}
        )
        self.optimizer = torch.optim.Adam(self.actor_parameters, lr=self.learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic_parameters, lr=self.learning_rate)

    def prepare_actor_update(self):
        # Checkpoints made by the old warmup can contain lr=0.01. Restore the
        # configured rate through the first unfrozen update, including resumes
        # exactly at that boundary. Later resumes retain their adapted actor LR.
        if self.freeze_actor_updates > 0:
            if self.completed_updates <= self.freeze_actor_updates:
                self.learning_rate = self.actor_warmup_learning_rate
                for group in self.optimizer.param_groups:
                    group["lr"] = self.learning_rate
            # Actor KL must not control the critic's learning rate.
            for group in self.critic_optimizer.param_groups:
                group["lr"] = self.actor_warmup_learning_rate

    def compute_returns(self, obs):
        if not self.is_multi_gpu:
            return super().compute_returns(obs)
        last_values = self.policy.evaluate(obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam, normalize_advantage=False)
        if not self.normalize_advantage_per_mini_batch:
            self.storage.advantages.copy_(normalize_advantages(self.storage.advantages))

    def update(self):
        norm = getattr(self.policy, "release_value_normalizer", None)
        if norm is None:
            return self._update_release()
        update_normalization(norm, self.storage.returns.flatten(0, 1))
        self.storage.returns.copy_(norm(self.storage.returns))
        self.storage.values.copy_(norm(self.storage.values))
        self.policy.release_normalized_value = True
        try:
            return self._update_release()
        finally:
            self.policy.release_normalized_value = False

    def _update_release(self):  # noqa: C901
        self.prepare_actor_update()
        tracking_metrics = {}
        mean_clip_fraction = 0.0
        mean_approx_kl = 0.0
        kl_stats = []
        tracking_metrics["advantage_mean"] = self.storage.advantages.mean().detach()
        tracking_metrics["advantage_std"] = self.storage.advantages.std().detach()
        metric_sum = None
        metric_keys = None
        first_batch = True
        mean_bounds_loss = 0.0
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        # -- RND loss
        mean_rnd_loss = 0 if self.rnd else None
        # -- Symmetry loss
        mean_symmetry_loss = 0 if self.symmetry else None

        # generator for mini batches
        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )
        else:
            generator = self.storage.mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )

        # iterate over batches
        for (
            obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
        ) in generator:
            # number of augmentations per sample
            # we start with 1 and increase it if we use symmetry augmentation
            num_aug = 1
            # original batch size
            # we assume policy group is always there and needs augmentation
            original_batch_size = obs_batch.batch_size[0]

            # check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (
                        normalize_advantages(advantages_batch)
                        if self.is_multi_gpu
                        else (advantages_batch - advantages_batch.mean())
                        / (advantages_batch.std() + 1e-8)
                    )

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # returned shape: [batch_size * num_aug, ...]
                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch,
                    actions=actions_batch,
                    env=self.symmetry["_env"],
                )
                # compute number of augmentations per sample
                # we assume policy group is always there and needs augmentation
                num_aug = int(obs_batch.batch_size[0] / original_batch_size)
                # repeat the rest of the batch
                # -- actor
                old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
                # -- critic
                target_values_batch = target_values_batch.repeat(num_aug, 1)
                advantages_batch = advantages_batch.repeat(num_aug, 1)
                returns_batch = returns_batch.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: we need to do this because we updated the policy with the new parameters
            # -- actor
            self.policy.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            # -- critic
            value_batch = self.policy.evaluate(
                obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1]
            )
            # -- entropy
            # we only keep the entropy of the first augmentation (the original one)
            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]

            # KL
            if (
                self.completed_updates >= self.freeze_actor_updates
                and self.desired_kl is not None
                and self.schedule == "adaptive"
            ):
                with torch.inference_mode():
                    if hasattr(self.policy, "behavior_kl"):
                        kl = self.policy.behavior_kl(old_mu_batch, old_sigma_batch)
                    else:
                        kl = torch.sum(
                            torch.log(sigma_batch / old_sigma_batch)
                            + (
                                torch.square(old_sigma_batch)
                                + torch.square(old_mu_batch - mu_batch)
                            )
                            / (2.0 * torch.square(sigma_batch))
                            - 0.5,
                            axis=-1,
                        )
                    kl_mean = torch.mean(kl)

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate
                    # Perform this adaptation only on the main process
                    # TODO: Is this needed? If KL-divergence is the "same" across all GPUs,
                    #       then the learning rate should be the same across all GPUs.
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(self.min_learning_rate, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    kl_stats.append((kl_mean, self.learning_rate))
                    # Update the learning rate for all parameter groups
                    groups = self.optimizer.param_groups
                    if self.freeze_actor_updates == 0:
                        groups = groups + self.critic_optimizer.param_groups
                    for param_group in groups:
                        param_group["lr"] = self.learning_rate

            if first_batch:
                mismatch = (
                    (actions_log_prob_batch.detach() - old_actions_log_prob_batch.squeeze(-1))
                    .abs()
                    .max()
                )
                mean_delta = (mu_batch - old_mu_batch).abs().max()
                sigma_delta = (sigma_batch - old_sigma_batch).abs().max()
                # Summing 22 Gaussian log-probabilities can amplify tiny
                # float32 differences in an otherwise unchanged distribution.
                # Keep strict checks on the distribution parameters and only
                # fail on a joint log-probability change large enough to alter
                # action likelihoods materially (about a 1% ratio change).
                if mismatch > 1e-2 or mean_delta > 1e-4 or sigma_delta > 1e-4:
                    raise RuntimeError(
                        f"Behavior distribution changed before PPO update: log-prob delta={float(mismatch)}, mean delta={float(mean_delta)}, sigma delta={float(sigma_delta)}, TF32={torch.backends.cuda.matmul.allow_tf32}, precision={torch.get_float32_matmul_precision()}"
                    )
                tracking_metrics["old_log_prob_max_error"] = mismatch.detach()

            # Surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            with torch.no_grad():
                log_ratio = actions_log_prob_batch - old_actions_log_prob_batch.squeeze(-1)
                mean_approx_kl += (torch.expm1(log_ratio) - log_ratio).mean()
            mean_clip_fraction += (
                ((ratio.detach() - 1).abs() > self.clip_param).float().mean()
            )
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch.mean()
            )
            bounds_loss = (mu_batch.abs() - 1.1).clamp_min(0).square().sum(-1).mean()
            loss = loss + self.bounds_loss_coef * bounds_loss

            # Symmetry loss
            if self.symmetry:
                # obtain the symmetric actions
                # if we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(
                        obs=obs_batch, actions=None, env=self.symmetry["_env"]
                    )
                    # compute number of augmentations per sample
                    num_aug = int(obs_batch.shape[0] / original_batch_size)

                # actions predicted by the actor for symmetrically-augmented observations
                mean_actions_batch = self.policy.act_inference(obs_batch.detach().clone())

                # compute the symmetrically augmented actions
                # note: we are assuming the first augmentation is the original one.
                #   We do not use the action_batch from earlier since that action was sampled from the distribution.
                #   However, the symmetry loss is computed using the mean of the distribution.
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )

                # compute the loss (we skip the first augmentation as it is the original one)
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:],
                    actions_mean_symm_batch.detach()[original_batch_size:],
                )
                # add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # Random Network Distillation loss
            # TODO: Move this processing to inside RND module.
            if self.rnd:
                # extract the rnd_state
                # TODO: Check if we still need torch no grad. It is just an affine transformation.
                with torch.no_grad():
                    rnd_state_batch = self.rnd.get_rnd_state(obs_batch[:original_batch_size])
                    rnd_state_batch = self.rnd.state_normalizer(rnd_state_batch)
                # predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                # compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            if self.policy.reconstruction_weight != 0:
                reconstruction, metrics = self.policy.actor.reconstruction(
                    None, reuse_actor_forward=True
                )
                loss = loss + self.policy.reconstruction_weight * reconstruction
                if metric_keys is None:
                    metric_keys = list(metrics)
                values = torch.stack([metrics[key].detach() for key in metric_keys])
                if metric_sum is None:
                    metric_sum = values
                else:
                    metric_sum.add_(values)
            if first_batch and hasattr(self.policy.actor, "encoder"):

                def grad_norm(objective, params):
                    grads = torch.autograd.grad(
                        objective, params, retain_graph=True, allow_unused=True
                    )
                    return (
                        torch.stack([g.detach().square().sum() for g in grads if g is not None])
                        .sum()
                        .sqrt()
                    )

                encoder = list(self.policy.actor.encoder.parameters())
                policy_loss = (
                    surrogate_loss
                    - self.entropy_coef * entropy_batch.mean()
                    + self.bounds_loss_coef * bounds_loss
                )
                tracking_metrics["policy_encoder_grad_norm"] = grad_norm(policy_loss, encoder)
                if self.policy.reconstruction_weight != 0:
                    tracking_metrics["weighted_rec_encoder_grad_norm"] = grad_norm(
                        self.policy.reconstruction_weight * reconstruction, encoder
                    )

            # Compute the gradients
            # -- For PPO
            self.optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            loss.backward()
            # -- For RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()  # type: ignore
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients
            # -- For PPO
            nn.utils.clip_grad_norm_(self.actor_parameters, self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic_parameters, self.max_grad_norm)
            if first_batch:
                for name, module in [
                    ("encoder", getattr(self.policy.actor, "encoder", None)),
                    ("control", self.policy.actor.control),
                    ("motion", getattr(self.policy.actor, "motion", None)),
                    ("critic", self.policy.critic),
                ]:
                    if module is None or (name == "motion" and self.policy.reconstruction_weight == 0):
                        continue
                    grads = [
                        p.grad.detach().square().sum()
                        for p in module.parameters()
                        if p.grad is not None
                    ]
                    tracking_metrics[name + "_grad_norm"] = torch.stack(grads).sum().sqrt()
                first_batch = False
            if self.completed_updates >= self.freeze_actor_updates:
                self.optimizer.step()
            self.critic_optimizer.step()
            # -- For RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # Store the losses
            mean_bounds_loss += bounds_loss.detach()
            mean_value_loss += value_loss.detach()
            mean_surrogate_loss += surrogate_loss.detach()
            mean_entropy += entropy_batch.mean().detach()
            # -- RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # -- Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        # -- For PPO
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        # -- For RND
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        # -- For Symmetry
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates
        # -- Clear the storage
        self.policy.finish_normalization(self.storage.observations.flatten(0, 1))
        self.storage.clear()

        # construct the loss dictionary
        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        loss_dict["approx_kl"] = mean_approx_kl / num_updates
        loss_dict["clip_fraction"] = mean_clip_fraction / num_updates
        if kl_stats:
            kls, rates = zip(*kl_stats, strict=True)
            kl_values = torch.stack(kls)
            loss_dict["analytic_kl"] = kl_values.mean().item()
            loss_dict["analytic_kl_max"] = kl_values.max().item()
            loss_dict["min_batch_lr"] = min(rates)
            loss_dict["max_batch_lr"] = max(rates)
            loss_dict["lr_floor_fraction"] = sum(
                lr <= self.min_learning_rate for lr in rates
            ) / len(rates)
        if getattr(self.policy, "noise_std_type", None) == "scalar":
            std = self.policy.std.detach()
            loss_dict["min_action_std"] = std.min().item()
            loss_dict["max_action_std"] = std.max().item()
        loss_dict["actor_learning_rate"] = self.optimizer.param_groups[0]["lr"]
        loss_dict["critic_learning_rate"] = self.critic_optimizer.param_groups[0]["lr"]
        loss_dict["bounds"] = mean_bounds_loss / num_updates
        loss_dict["tracking/button_actor_frozen"] = float(
            self.completed_updates < self.freeze_actor_updates
        )
        for key, value in tracking_metrics.items():
            loss_dict["tracking/" + key] = float(value)
        if metric_sum is not None:
            for key, value in zip(metric_keys, metric_sum / num_updates, strict=False):
                loss_dict["tracking/" + key] = float(value)
        self.completed_updates += 1
        return {key: float(value) for key, value in loss_dict.items()}
