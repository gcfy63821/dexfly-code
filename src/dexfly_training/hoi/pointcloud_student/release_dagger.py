"""Release-style beta-mixed DAgger, adapted to Tracking palm-cloud observations.

Matches dexx_release/algo/dagger/dagger_pointcloud.py: reset each outer round,
convex action blend, persistent FIFO CPU fp32 replay, shuffled full-buffer MSE
training, AdamW and beta decay. No PPO or reward optimization.
"""

import json
import time

import torch

from .model import INPUT_KEYS


class FIFOReplay:
    """CPU ring buffer; samples are independent copies, newest capacity rows retained."""

    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity, self.size, self.cursor = capacity, 0, 0
        self.data = {}

    def add(self, values):
        count = len(next(iter(values.values())))
        if not self.data:
            self.data = {
                k: torch.empty(
                    (self.capacity, *v.shape[1:]),
                    dtype=torch.bool if v.dtype == torch.bool else torch.float32,
                )
                for k, v in values.items()
            }
        # Batch larger than capacity: retain only the most recent examples.
        skip = max(0, count - self.capacity)
        for k, v in values.items():
            x = v[skip:].detach().to(device="cpu", dtype=self.data[k].dtype)
            n = len(x)
            first = min(n, self.capacity - self.cursor)
            self.data[k][self.cursor : self.cursor + first].copy_(x[:first])
            if first < n:
                self.data[k][: n - first].copy_(x[first:])
        self.cursor = (self.cursor + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def batches(self, batch_size):
        order = torch.randperm(self.size)
        for start in range(0, self.size - batch_size + 1, batch_size):
            ids = order[start : start + batch_size]
            yield {k: v[ids] for k, v in self.data.items()}


def run_release_dagger(
    a, student, wrapped, env, cmd, cloud, expert, label_table, teacher_lengths, metadata
):
    if a.resume:
        raise ValueError(
            "Release DAgger experiment starts from scratch; replay resume is not implemented"
        )
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=a.learning_rate, weight_decay=1e-5, fused=True
    )
    replay = FIFOReplay(a.max_buffer)
    metadata = dict(
        metadata,
        algorithm="release_beta_mixed_fifo_dagger",
        rollout_reset="each_outer_iteration",
        reward_optimization=False,
    )
    (a.output / "params/student.json").write_text(json.dumps(metadata, indent=2))
    beta, total_samples, started = a.beta_init, 0, time.time()
    for iteration in range(1, a.updates + 1):
        wrapped.reset()
        cloud.reset()
        groups = wrapped.get_observations()
        student.eval()
        reset_count, valid_sum, empty_sum, command_sum = 0, 0.0, 0.0, 0.0
        begin = time.time()
        for step in range(a.rollout_steps):
            with torch.no_grad():
                frames = cmd.time_step.clamp_max(label_table.shape[1] - 1)
                command = label_table[torch.arange(a.num_envs, device=env.device), frames]
                obs = cloud.observe(command)
                target = expert(groups).clamp(-1.0, 1.0)
                # Release clips inference student output before convex blending.
                student_action = student(obs).clamp(-1.0, 1.0)
                action = (beta * target + (1.0 - beta) * student_action).clamp(-1.0, 1.0)
                replay.add({**{k: obs[k] for k in INPUT_KEYS}, "target": target})
                valid_sum += float(obs["scene_mask"].float().mean())
                empty_sum += float((~obs["scene_mask"].any(-1)).float().mean())
                command_sum += float(obs["command"].mean())
                if iteration == 1 and step == 0:
                    torch.save(
                        {k: v[:2].cpu() for k, v in obs.items()}, a.output / "observation_sample.pt"
                    )
                groups, _, done, _ = wrapped.step(action)
                manual_ids = ((cmd.time_step >= teacher_lengths) & ~done.bool()).nonzero().flatten()
                if len(manual_ids):
                    env._reset_idx(manual_ids)
                    env.scene.write_data_to_sim()
                    env.sim.forward()
                    env.scene.update(env.physics_dt)
                    groups = env.observation_manager.compute()
                    done[manual_ids] = True
                ids = done.nonzero().flatten()
                reset_count += len(ids)
                cloud.reset(ids)
        total_samples += a.num_envs * a.rollout_steps
        rollout_s = time.time() - begin
        if valid_sum == 0:
            raise RuntimeError("Empty point clouds in DAgger rollout")
        student.train()
        begin = time.time()
        loss_sum, batches = 0.0, 0
        for _ in range(a.epochs):
            for cpu_batch in replay.batches(a.batch_size):
                batch = {k: v.to(env.device, non_blocking=True) for k, v in cpu_batch.items()}
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    prediction = student(batch)
                    loss = torch.nn.functional.mse_loss(prediction.float(), batch["target"])
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite DAgger loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                loss_sum += float(loss.detach())
                batches += 1
        if not batches:
            raise ValueError("Buffer smaller than training minibatch")
        metrics = dict(
            iteration=iteration,
            beta=beta,
            dagger_loss=loss_sum / batches,
            buffer_size=replay.size,
            samples=total_samples,
            train_batches=batches,
            rollout_s=rollout_s,
            training_s=time.time() - begin,
            point_valid_fraction=valid_sum / a.rollout_steps,
            empty_cloud_fraction=empty_sum / a.rollout_steps,
            command_one_fraction=command_sum / a.rollout_steps,
            resets=reset_count,
            elapsed_s=time.time() - started,
        )
        print(json.dumps(metrics), flush=True)
        with (a.output / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(metrics) + "\n")
        beta = max(0.0, beta * a.beta_decay)
        if iteration % a.save_interval == 0 or iteration == a.updates:
            torch.save(
                dict(
                    student_state_dict=student.state_dict(),
                    optimizer_state_dict=optimizer.state_dict(),
                    metadata=metadata,
                    updates=iteration,
                    beta=beta,
                    samples=total_samples,
                ),
                a.output / f"student_{iteration:04d}.pt",
            )
    (a.output / "complete.json").write_text(json.dumps(metrics, indent=2))
