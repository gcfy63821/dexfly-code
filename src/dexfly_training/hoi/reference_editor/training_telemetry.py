"""Observe rewards before auto-reset, and emit per-update experiment metrics."""

import json
import math
from pathlib import Path

import torch


class TaskMetrics:
    def __init__(self, device):
        # env steps, reward sum, object frames, contacts, hover frames, hover contacts
        self.values = torch.zeros(2, 6, device=device, dtype=torch.float64)

    def add(self, reward, mode, contact, object_present, hover):
        if not torch.isfinite(reward).all():
            raise RuntimeError("Nonfinite reward during restored button training")
        for i, selected in enumerate((mode == 0, mode != 0)):
            objects = selected & object_present
            waiting = objects & hover
            self.values[i] += torch.stack(
                (
                    selected.sum(),
                    reward[selected].double().sum(),
                    objects.sum(),
                    (objects & contact).sum(),
                    waiting.sum(),
                    (waiting & contact).sum(),
                )
            )

    def flush(self):
        result = {}
        for name, values in zip(
            ("original", "command_timed"), self.values.cpu().tolist(), strict=False
        ):
            steps, rewards, frames, contacts, hovering, hover_contacts = values
            result[name] = dict(
                env_steps=int(steps),
                mean_reward=rewards / steps if steps else None,
                object_frames=int(frames),
                contact_frame_fraction=contacts / frames if frames else None,
                hover_frames=int(hovering),
                hover_contact_fraction=hover_contacts / hovering if hovering else None,
            )
        self.values.zero_()
        return result


def install_training_telemetry(env, runner, output):
    """Instrumentation only: pass reward tensors through without modifications."""
    from ..system0_v1.environment import _contact

    editor = env.button_training_editor
    metrics = TaskMetrics(env.device)
    compute = env.reward_manager.compute

    def compute_and_record(*args, **kwargs):
        reward = compute(*args, **kwargs)
        contact = (_contact(env).norm(dim=-1) > 0.5).sum(-1) >= 2
        hover = (editor.elapsed >= editor.pause) & (
            (editor.mode == 1)
            | ((editor.mode == 2) & (editor.elapsed < editor.pause + editor.delay))
        )
        metrics.add(reward, editor.mode, contact, editor.cmd.object_present, hover)
        return reward

    env.reward_manager.compute = compute_and_record
    timeout_frames = [0]
    process = runner.alg.process_env_step

    def process_and_verify(obs, reward, dones, extras):
        if "time_outs" not in extras:
            raise RuntimeError("Missing timeout mask: bootstrap cannot be verified")
        if runner.alg.rnd:
            raise RuntimeError("Restored recipe unexpectedly enabled intrinsic rewards")
        step = runner.alg.storage.step
        timeout = extras["time_outs"].to(runner.alg.device)
        expected = reward + runner.alg.gamma * (
            runner.alg.transition.values * timeout.unsqueeze(1)
        ).squeeze(1)
        process(obs, reward, dones, extras)
        stored = runner.alg.storage.rewards[step].squeeze(-1)
        if not torch.equal(stored, expected):
            raise RuntimeError("Stored PPO reward does not match timeout bootstrap formula")
        timeout_frames[0] += int(timeout.sum())

    runner.alg.process_env_step = process_and_verify
    log = runner.log
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    def log_and_record(locs, *args, **kwargs):
        loss = locs["loss_dict"]
        policy = runner.alg.policy
        std = policy.std if policy.noise_std_type == "scalar" else policy.log_std.exp()
        record = dict(
            iteration=int(locs["it"]),
            learning_rate=runner.alg.optimizer.param_groups[0]["lr"],
            critic_learning_rate=runner.alg.critic_optimizer.param_groups[0]["lr"],
            approx_kl=float(loss["approx_kl"]),
            clip_fraction=float(loss["clip_fraction"]),
            action_std_mean=float(std.detach().mean()),
            action_std=std.detach().cpu().tolist(),
            timeout_bootstrap_frames=timeout_frames[0],
            tasks=metrics.flush(),
        )
        timeout_frames[0] = 0
        for key in (
            "learning_rate",
            "critic_learning_rate",
            "approx_kl",
            "clip_fraction",
            "action_std_mean",
        ):
            if not math.isfinite(record[key]):
                raise RuntimeError(f"Nonfinite training metric: {key}")
        with output.open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        log(locs, *args, **kwargs)

    runner.log = log_and_record
    return metrics
