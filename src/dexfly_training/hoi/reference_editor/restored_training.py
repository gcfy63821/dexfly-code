"""Restored-recipe task allocation and schedules, using the shared L3-prime editor."""

import csv
import json
from pathlib import Path

import torch

from .training_adapter import BatchedButtonTeacher
from .training_clock import ALWAYS_ZERO, DELAYED_HOLD, ORIGINAL


class RestoredButtonTeacher(BatchedButtonTeacher):
    def __init__(self, env, settings):
        super().__init__(
            env,
            settings["event_manifest"],
            [0.0, 0.15, 0.85, 0.0],
            delay_max_s=settings["delay_max_frames"] * env.step_dt,
            hold_max_s=settings["hold_frames"] * env.step_dt,
        )
        allocation = json.loads(Path(settings["mode_allocation"]).read_text())
        source_scene = json.loads(Path(allocation["source_scene"]).read_text())
        if list(map(str, self.cmd.cfg.sequences)) != source_scene:
            raise ValueError("Mode allocation does not match actual reference slots")
        modes = allocation["modes"]
        if len(modes) != env.num_envs or set(modes) != {"original", "command_timed"}:
            raise ValueError("Expected one original/command_timed mode per environment")
        self.edited_slots = torch.tensor([m == "command_timed" for m in modes], device=env.device)
        if int(self.edited_slots.sum()) * 2 != env.num_envs:
            raise ValueError("Expected exactly 50% edited environment slots")
        priority = {
            row["descriptor_path"]
            for row in csv.DictReader(Path(settings["priority_manifest"]).open())
        }
        counts = {}
        for mode in ("original", "command_timed"):
            paths = [p for p, m in zip(source_scene, modes, strict=False) if m == mode]
            selected = [p for p in paths if p in priority]
            fraction = len(selected) / len(paths)
            if set(selected) != priority or abs(fraction - 0.237) > 0.02:
                raise ValueError(f"{mode} actual priority sampling violates the experiment plan")
            counts[mode] = dict(
                slots=len(paths),
                priority_slots=len(selected),
                priority_unique=len(set(selected)),
                priority_fraction=fraction,
            )
        print("[RestoredButtonActualAllocation]", json.dumps(counts), flush=True)
        self.allocation_counts = counts
        if (self.close[self.edited_slots] < 1).any():
            raise ValueError(
                "Edited slot missing a validated close_frame; cannot fall back to original"
            )
        if (self.close[self.edited_slots] >= self.length[self.edited_slots]).any():
            raise ValueError("Edited close_frame outside reference")
        self.schedule_generator = torch.Generator(device=env.device)
        self.schedule_generator.manual_seed(int(settings["schedule_seed"]))
        self.episode_serial = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        self.episode_log = Path(settings["episode_log"])
        self.episode_log.parent.mkdir(parents=True, exist_ok=True)
        self.fixed_hold = int(settings["hold_frames"])
        if self.delay_max_steps < 0 or self.fixed_hold < 0:
            raise ValueError("Delay and hold must be nonnegative")

    def prepare_reset(self, ids):
        # Episode records distinguish actual flips from scheduled flips; early
        # terminations must not acquire a flip that never happened.
        self._record(ids, finished=True)
        self.episode_serial[ids] += 1
        edited = self.edited_slots[ids]
        always_zero = (
            torch.rand(len(ids), device=self.env.device, generator=self.schedule_generator) < 0.15
        )
        self.mode[ids] = torch.where(
            edited, torch.where(always_zero, ALWAYS_ZERO, DELAYED_HOLD), ORIGINAL
        )
        sampled_delay = torch.randint(
            self.delay_max_steps + 1,
            (len(ids),),
            device=self.env.device,
            generator=self.schedule_generator,
        )
        self.delay[ids] = torch.where(
            edited, torch.where(always_zero, self.delay_max_steps, sampled_delay), 0
        )
        self.hold[ids] = torch.where(edited, self.fixed_hold, self.cmd.held_step_target[ids])
        self.mode_samples += torch.bincount(self.mode[ids], minlength=4)
        self.released[ids] = False
        self.support_steps[ids] = 0
        self.release_age[ids] = 0
        self.waiting_started[ids] = False
        self.release_timed_out[ids] = False
        self.cmd.time_step[ids] = torch.where(edited, 0, self.cmd.time_step[ids])
        self.elapsed[ids] = self.cmd.time_step[ids]
        self.cached_packet = None
        self._record(ids, finished=False)

    def done_at(self):
        end = self.length - 1
        delay = torch.where(self.mode == ALWAYS_ZERO, self.delay_max_steps, self.delay)
        return end + torch.where(self.mode == ORIGINAL, 0, delay) + self.hold

    def _record(self, ids, *, finished):
        if not hasattr(self, "episode_serial"):
            return
        rows = []
        values = (
            torch.stack(
                (
                    ids,
                    self.episode_serial[ids],
                    self.mode[ids],
                    self.pause[ids],
                    self.delay[ids],
                    self.elapsed[ids],
                ),
                -1,
            )
            .cpu()
            .tolist()
        )
        for slot, episode, mode, pause, delay, elapsed in values:
            if episode < 0:
                continue
            planned = pause + delay if mode == DELAYED_HOLD else None
            actual = planned if planned is not None and elapsed >= planned else None
            rows.append(
                dict(
                    event="end" if finished else "start",
                    env_id=slot,
                    episode=episode,
                    mode="original" if mode == ORIGINAL else "command_timed",
                    always_zero=mode == ALWAYS_ZERO,
                    hover_frames=delay,
                    planned_button_flip_frame=planned,
                    button_flip_frame=actual,
                    elapsed_frames=elapsed,
                )
            )
        if rows:
            with self.episode_log.open("a") as stream:
                stream.write("".join(json.dumps(row) + "\n" for row in rows))
