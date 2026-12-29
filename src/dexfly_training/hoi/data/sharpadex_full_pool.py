"""Stream complete SharpaDex train segments through fixed-size GPU reference buffers."""

import json
from pathlib import Path

import numpy as np
import torch


class SharpaDexFullPool:
    def __init__(self, root, sequences, num_envs, device, seed=42, coverage_path=None):
        root = Path(root)
        self.q = np.load(root / "q.npy", mmap_mode="r")
        self.time = np.load(root / "time.npy", mmap_mode="r")
        with np.load(root / "segments.npz") as data:
            self.start = data["start"].copy()
            self.stop = data["stop"].copy()
        self.sources = json.loads((root / "sources.json").read_text())
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(self.start))
        self.cursor = 0
        self.visited = np.zeros(len(self.start), dtype=bool)
        self.completed = np.zeros(len(self.start), dtype=bool)
        self.draws = 0
        self.coverage_path = Path(coverage_path) if coverage_path else None
        self.device = device
        records = [json.loads(Path(path).read_text()) for path in sequences]
        if len(records) != num_envs:
            raise ValueError("Dynamic SharpaDex training needs one scene template per environment")
        self.env_is_dynamic = torch.tensor(
            [
                record.get("kind") == "free_hand"
                and record.get("source_dataset") == "SharpaDex-v1.0"
                for record in records
            ],
            dtype=torch.bool,
            device=device,
        )
        if not self.env_is_dynamic.any():
            raise ValueError("SharpaDex pool configured without SharpaDex scene slots")
        self.current_segment = np.full(num_envs, -1, dtype=np.int32)
        self.absolute_start = np.zeros(num_envs, dtype=np.int64)
        self.full_steps = np.zeros(num_envs, dtype=np.int64)
        print(
            f"[SharpaDexFullPool] {len(self.sources)} complete train segments, "
            f"{len(self.q)} source frames, {int(self.env_is_dynamic.sum())} dynamic scenes",
            flush=True,
        )

    def _draw(self, count):
        chosen = []
        while count:
            take = min(count, len(self.order) - self.cursor)
            chosen.extend(self.order[self.cursor : self.cursor + take].tolist())
            self.cursor += take
            count -= take
            if self.cursor == len(self.order):
                self.order = self.rng.permutation(len(self.start))
                self.cursor = 0
        return np.asarray(chosen, dtype=np.int64)

    def _fill(self, cmd, ids):
        if ids.numel() == 0:
            return
        slots = cmd.env_episode[ids]
        if slots.unique().numel() != slots.numel():
            raise ValueError("Dynamic SharpaDex scenes require one reference slot per environment")
        env_ids = ids.cpu().numpy()
        padded = np.empty((len(env_ids), cmd.n_steps, 22), dtype=np.float32)
        lengths = np.empty(len(env_ids), dtype=np.int64)
        for row, env_id in enumerate(env_ids):
            segment = int(self.current_segment[env_id])
            lo, hi = int(self.start[segment]), int(self.stop[segment])
            source_time = self.time[lo:hi]
            relative_time = source_time - source_time[0]
            full_steps = max(2, int(np.ceil(relative_time[-1] / cmd.dt)) + 1)
            self.full_steps[env_id] = full_steps
            begin = int(self.absolute_start[env_id])
            length = min(cmd.n_steps, full_steps - begin)
            if length < 2:
                raise ValueError(f"SharpaDex stream too short at env {env_id}")
            sample_time = np.minimum(
                np.arange(begin, begin + length, dtype=np.float64) * cmd.dt, relative_time[-1]
            )
            q = self.q[lo:hi]
            for joint in range(22):
                padded[row, :length, joint] = np.interp(sample_time, relative_time, q[:, joint])
            padded[row, length:] = padded[row, length - 1]
            lengths[row] = length
        hand = torch.from_numpy(padded).to(cmd.device)
        valid = torch.from_numpy(lengths).to(cmd.device)
        cmd.ref_hand[slots] = hand
        cmd.ref_hand_ctrl[slots] = hand
        cmd.valid_steps[slots] = valid
        cmd.q_seed[slots] = hand[torch.arange(len(slots), device=cmd.device), valid - 1]
        cmd.ref_phase[slots] = 0  # Free motion has no grasp phase semantics.
        bank = getattr(cmd._env, "tracking_bank", None)
        if bank is not None:
            rows = bank["mapping"][slots]
            if rows.unique().numel() != rows.numel():
                raise ValueError("Tracking bank shared a dynamic SharpaDex row")
            bounds = cmd.robot.data.soft_joint_pos_limits[0, cmd.hand_ids]
            bank["features"][rows, :, :22] = (hand - bounds.mean(-1)) / (
                (bounds[:, 1] - bounds[:, 0]) / 2
            ).clamp_min(1e-6)
            bank["lengths"][rows] = valid

    def refresh(self, cmd, ids):
        ids = ids[self.env_is_dynamic[ids]]
        if ids.numel() == 0:
            return
        env_ids = ids.cpu().numpy()
        for env_id in env_ids:
            previous = int(self.current_segment[env_id])
            if (
                previous >= 0
                and self.absolute_start[env_id] + int(cmd.time_step[env_id])
                >= self.full_steps[env_id] - 1
            ):
                self.completed[previous] = True
        selected = self._draw(len(env_ids))
        self.current_segment[env_ids] = selected
        self.absolute_start[env_ids] = 0
        self.visited[selected] = True
        self._fill(cmd, ids)
        before = self.draws
        self.draws += len(selected)
        if self.coverage_path and (self.draws // 1000 != before // 1000 or before == 0):
            self.write_coverage()

    def advance(self, cmd, lookahead=32):
        """Slide the GPU buffer without ending or resetting the source episode."""
        ids = torch.nonzero(self.env_is_dynamic).flatten()
        if ids.numel() == 0:
            return
        env_ids = ids.cpu().numpy()
        position = cmd.time_step[ids].cpu().numpy()
        buffered = cmd.valid_steps[cmd.env_episode[ids]].cpu().numpy()
        has_more_source = self.absolute_start[env_ids] + buffered < self.full_steps[env_ids]
        rollover = (position >= buffered - lookahead) & has_more_source
        if not np.any(rollover):
            return
        update_ids = ids[torch.from_numpy(rollover).to(ids.device)]
        selected_envs = env_ids[rollover]
        self.absolute_start[selected_envs] += position[rollover]
        cmd.time_step[update_ids] = 0
        self._fill(cmd, update_ids)

    def write_coverage(self):
        if self.coverage_path is None:
            return
        row = dict(
            train_segments=len(self.sources),
            source_frames=len(self.q),
            visited_segments=int(self.visited.sum()),
            completed_segments=int(self.completed.sum()),
            completed_source_frames=int(
                (self.stop[self.completed] - self.start[self.completed]).sum()
            ),
            draws=self.draws,
            complete_passes=self.draws // len(self.start),
            episode_semantics="full continuous source segment; GPU buffer rollover does not reset environment",
        )
        self.coverage_path.write_text(json.dumps(row, indent=2) + "\n")
