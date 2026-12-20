# pyright: reportCallIssue=false
"""DexX-style supervised learner using existing H8 actor and FIFO replay."""

import copy
from pathlib import Path

import torch

from dexfly_interface.hoi.interaction.interface_student import InterfaceStudent
from dexfly_interface.history_models import build_model
from dexfly_interface.hoi.pointcloud_student.release_dagger import FIFOReplay

BETAS = (1.0, 0.75, 0.5, 0.25, 0.0)


def execute_action(tick, switch, open_action, student_action, teacher_action, algorithm, beta):
    action = student_action.clamp(-1, 1)
    if algorithm == "dexx":
        action = beta * teacher_action.clamp(-1, 1) + (1 - beta) * action
    return torch.where((tick < switch)[:, None], open_action, action).clamp(-1, 1)


def replay_values(batch):
    valid = batch["valid"].flatten().bool()
    return {
        "history": batch["history"].flatten(0, 1)[valid],
        "target": batch["teacher_action"].flatten(0, 1)[valid],
    }


class DaggerLearner:
    def __init__(self, saved, device, capacity=200000):
        self.saved = copy.deepcopy(saved)
        self.device = device
        self.student = (
            build_model(saved["metadata"])
            if saved["metadata"].get("architecture")
            else InterfaceStudent("contact_establishment_q", saved["metadata"]["history_length"])
        ).to(device)
        self.student.load_state_dict(saved["student_state_dict"])
        self.action_scale = torch.as_tensor(saved["action_scale"], device=device).float()
        self.action_offset = torch.as_tensor(saved["action_offset"], device=device).float()
        self.optimizer = torch.optim.AdamW(self.student.parameters(), lr=5e-5, weight_decay=1e-5)
        self.replay = FIFOReplay(capacity)
        self.updates = 0
        self.optimizer_steps = 0

    @torch.no_grad()
    def act(self, history, critic):
        self.student.eval()
        zero = torch.zeros(len(history), device=self.device)
        return self.student(history).clamp(-1, 1), zero, zero

    @torch.no_grad()
    def value(self, critic):
        return torch.zeros(len(critic), device=self.device)

    def restore(self, checkpoint, replay_path):
        state = torch.load(checkpoint / "rl_state.pt", map_location=self.device, weights_only=False)
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = state["updates"]
        self.optimizer_steps = state["optimizer_steps"]
        data = torch.load(replay_path, map_location="cpu", weights_only=False)
        if data["updates"] != self.updates:
            raise ValueError("Replay is not from the resumed checkpoint")
        self.replay.data = data["data"]
        self.replay.size = data["size"]
        self.replay.cursor = data["cursor"]
        self.replay.capacity = data["capacity"]

    def train_replay(self, epochs=5, batch_size=512):
        self.student.train()
        loss_sum = 0.0
        visits = 0
        steps = 0
        for _ in range(epochs):
            for cpu in self.replay.batches(batch_size):
                h = cpu["history"].to(self.device)
                target = cpu["target"].to(self.device)
                loss = (
                    self.student.supervised_loss(h, target)
                    if hasattr(self.student, "supervised_loss")
                    else (self.student(h) - target).square().mean()
                )
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite DAgger loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
                self.optimizer.step()
                loss_sum += float(loss.detach()) * len(h)
                visits += len(h)
                steps += 1
        if not steps:
            raise ValueError("Insufficient supervised samples for a minibatch")
        self.updates += 1
        self.optimizer_steps += steps
        return dict(
            online_dagger_loss=loss_sum / visits,
            optimizer_steps=steps,
            cumulative_optimizer_steps=self.optimizer_steps,
            optimized_sample_visits=visits,
            replay_size=self.replay.size,
        )

    def save(self, folder, metadata):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                **self.saved,
                "student_state_dict": {
                    k: v.detach().cpu() for k, v in self.student.state_dict().items()
                },
                "metadata": {**self.saved["metadata"], **metadata, "dagger_rounds": self.updates},
            },
            folder / "student.pt",
        )
        torch.save(
            dict(
                optimizer=self.optimizer.state_dict(),
                updates=self.updates,
                optimizer_steps=self.optimizer_steps,
            ),
            folder / "rl_state.pt",
        )

    def save_replay(self, path):
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        torch.save(
            dict(
                data=self.replay.data,
                size=self.replay.size,
                cursor=self.replay.cursor,
                capacity=self.replay.capacity,
                updates=self.updates,
            ),
            tmp,
        )
        tmp.replace(path)
