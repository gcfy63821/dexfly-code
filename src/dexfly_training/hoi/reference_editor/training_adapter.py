"""Batched button-timeline editor for Tracking teacher training.

All trajectory fields are sampled on one causal source clock and re-encoded
jointly. Only the actual current/past button can unlock the future reference.
"""

import json
from pathlib import Path

import torch

from ..control.tracking_reference import pack_reference, reference_batch
from ..control.spatial_augmentation import (
    transform_orientation,
    transform_position,
    transform_wrist,
)
from .command_timed import source_indices
from .features import encode_timeline_samples
from .training_clock import ALWAYS_ZERO, DELAYED_HOLD, ORIGINAL, RETURN_RELEASE


class BatchedButtonTeacher:
    def __init__(
        self,
        env,
        event_manifest,
        probabilities,
        delay_max_s=2.0,
        hold_max_s=6.0,
        warmup_steps=0,
        ramp_steps=0,
    ):
        self.env = env
        self.cmd = env.command_manager.get_term("reference")
        cmd = self.cmd
        rows = json.loads(Path(event_manifest).read_text())
        by_path = {str(row["descriptor"]): row for row in rows if row.get("editable")}
        close = [
            int(by_path[str(path)]["close_frame"]) if str(path) in by_path else 0
            for path in cmd.cfg.sequences
        ]
        self.close_by_episode = torch.tensor(close, device=env.device, dtype=torch.long)
        self.probabilities = torch.tensor(probabilities, device=env.device, dtype=torch.float32)
        if (
            self.probabilities.shape != (4,)
            or (self.probabilities < 0).any()
            or not torch.isclose(self.probabilities.sum(), self.probabilities.new_tensor(1.0))
        ):
            raise ValueError(
                "Button schedule probabilities must be four nonnegative values summing to one"
            )
        self.delay_max_steps = round(delay_max_s / env.step_dt)
        self.hold_max_steps = round(hold_max_s / env.step_dt)
        self.warmup_steps = int(warmup_steps)
        self.ramp_steps = int(ramp_steps)
        n = env.num_envs
        self.mode = torch.zeros(n, dtype=torch.long, device=env.device)
        self.elapsed = torch.zeros(n, dtype=torch.long, device=env.device)
        self.delay = torch.zeros_like(self.elapsed)
        self.hold = torch.zeros_like(self.elapsed)
        self.released = torch.zeros(n, dtype=torch.bool, device=env.device)
        self.support_steps = torch.zeros_like(self.elapsed)
        self.release_age = torch.zeros_like(self.elapsed)
        self.waiting_started = torch.zeros(n, dtype=torch.bool, device=env.device)
        self.release_timed_out = torch.zeros(n, dtype=torch.bool, device=env.device)
        self.mode_samples = torch.zeros(4, dtype=torch.long, device=env.device)
        self.wait_starts = torch.zeros((), dtype=torch.long, device=env.device)
        self.supported_releases = torch.zeros((), dtype=torch.long, device=env.device)
        self.unsupported_returns = torch.zeros((), dtype=torch.long, device=env.device)
        self.cached_packet = None
        self.hand = self.wrist = self.object_pos = self.object_quat = None
        self.refresh()
        cmd.button_reference_editor = self
        cmd.button_training_editor = self
        cmd.clock_paused = True
        env.button_reference_editor = self

    @property
    def close(self):
        return self.close_by_episode[self.cmd.env_episode]

    @property
    def pause(self):
        return (self.close - 1).clamp_min(0)

    @property
    def length(self):
        return self.cmd.valid_steps[self.cmd.env_episode]

    def prepare_reset(self, ids):
        cmd = self.cmd
        if self.ramp_steps == 0:
            progress = float(self.env.common_step_counter >= self.warmup_steps)
        else:
            progress = (self.env.common_step_counter - self.warmup_steps) / self.ramp_steps
            progress = min(1.0, max(0.0, progress))
        probability = self.probabilities * progress
        probability = probability.clone()
        probability[ORIGINAL] += 1.0 - progress
        sampled = torch.multinomial(probability.expand(len(ids), -1), 1).squeeze(-1)
        eligible = self.close_by_episode[cmd.env_episode[ids]] > 0
        self.mode[ids] = torch.where(eligible, sampled, ORIGINAL)
        self.mode_samples += torch.bincount(self.mode[ids], minlength=4)
        self.delay[ids] = torch.randint(
            self.delay_max_steps + 1, (len(ids),), device=self.env.device
        )
        self.hold[ids] = torch.randint(self.hold_max_steps + 1, (len(ids),), device=self.env.device)
        if getattr(self.env.cfg, "tracking_button_hold_editable_only", False):
            self.hold[ids] = torch.where(eligible, self.hold[ids], 0)
        self.released[ids] = False
        self.support_steps[ids] = 0
        self.release_age[ids] = 0
        self.waiting_started[ids] = False
        self.release_timed_out[ids] = False
        cmd.time_step[ids] = torch.where(self.mode[ids] == ORIGINAL, cmd.time_step[ids], 0)
        self.elapsed[ids] = cmd.time_step[ids]
        self.cached_packet = None

    def after_reset(self):
        self.refresh()

    def _indices(self, offsets):
        """Source indices and return/release flags at requested future offsets."""
        t = self.elapsed[:, None] + offsets[None, :]
        pause = self.pause[:, None]
        end = self.length[:, None] - 1
        mode = self.mode[:, None]
        flipped = self.elapsed[:, None] >= pause + self.delay[:, None]
        original = source_indices(
            t,
            pause=pause,
            end=end,
            flipped=flipped,
            on_frame=pause + self.delay[:, None],
            backend=torch,
            mode="original",
        )
        waiting = source_indices(
            t,
            pause=pause,
            end=end,
            flipped=torch.zeros_like(flipped),
            on_frame=pause + self.delay[:, None],
            backend=torch,
        )
        forward = source_indices(
            t,
            pause=pause,
            end=end,
            flipped=flipped,
            on_frame=pause + self.delay[:, None],
            backend=torch,
        )
        forward_end = end + self.delay[:, None]
        return_start = forward_end + self.hold[:, None]
        returning = (
            (mode == RETURN_RELEASE) & flipped & (t >= return_start) & ~self.released[:, None]
        )
        reverse = (end - (t - return_start).clamp_min(0)).maximum(pause)
        index = torch.where(
            mode == ORIGINAL, original, torch.where(mode == ALWAYS_ZERO, waiting, forward)
        )
        index = torch.where(returning, reverse, index)
        index = torch.where(((mode == RETURN_RELEASE) & self.released[:, None]), pause, index)
        return index, returning

    def sample(self, offsets):
        cmd = self.cmd
        index, returning = self._indices(offsets)
        episode = cmd.env_episode[:, None]
        q = cmd.ref_hand[episode, index].clone()
        end_q = cmd.ref_hand[cmd.env_episode, self.length - 1]
        q = torch.where(returning[..., None], end_q[:, None], q)
        wrist = cmd.ref_wrist[episode, index]
        object_pos = cmd.ref_object_pos[episode, index]
        object_quat = cmd.ref_object_quat[episode, index]
        if any(cmd.cfg.spatial_translation_m) or cmd.cfg.spatial_yaw_rad:
            pivot = cmd.spatial_pivot[:, None]
            shift = cmd.spatial_translation[:, None]
            yaw = cmd.spatial_yaw[:, None]
            wrist = transform_wrist(wrist, pivot, shift, yaw)
            object_pos = transform_position(object_pos, pivot, shift, yaw)
            object_quat = transform_orientation(object_quat, yaw)
        return q, wrist, object_pos, object_quat, index

    def refresh(self):
        q, wrist, pos, quat, index = self.sample(
            torch.zeros(1, device=self.env.device, dtype=torch.long)
        )
        self.hand, self.wrist = q[:, 0], wrist[:, 0]
        self.object_pos, self.object_quat = pos[:, 0], quat[:, 0]
        self.current_source_index = index[:, 0]
        self.cmd.time_step[:] = self.current_source_index
        self.cached_packet = None

    def packet(self):
        if self.cached_packet is not None:
            return self.cached_packet
        env, cmd = self.env, self.cmd
        offsets = torch.round(
            torch.arange(env.cfg.tracking_frames, device=env.device)
            * env.cfg.tracking_spacing_s
            / env.step_dt
        ).long()
        q, wrist, pos, quat, _ = self.sample(offsets)
        _, old_wrist, old_pos, old_quat, _ = self.sample(offsets - 1)
        robot = cmd.robot
        palm_id = env.v1_palm_id
        actual_pos = robot.data.body_pos_w[:, palm_id] - env.scene.env_origins
        actual_q = robot.data.body_quat_w[:, palm_id][:, [1, 2, 3, 0]]
        bounds = robot.data.soft_joint_pos_limits[0, cmd.hand_ids]
        edited = encode_timeline_samples(
            q,
            wrist,
            pos,
            quat,
            old_wrist,
            old_pos,
            old_quat,
            actual_pos,
            actual_q,
            bounds,
            env.v1_fk,
            cmd.object_present,
            env.step_dt,
        )
        # Preserve the original checkpoint's exact reference implementation on
        # original episodes; only edited modes use the new causal encoder.
        bank = env.tracking_bank
        features, mask, valid = reference_batch(
            cmd,
            bank,
            env.cfg.tracking_frames,
            env.cfg.tracking_spacing_s,
            actual_palm=(actual_pos, actual_q)
            if getattr(env.cfg, "tracking_no_wrist_xyz", False)
            else None,
        )
        original = pack_reference(features, mask, valid)
        packet = torch.where((self.mode == ORIGINAL)[:, None], original, edited)
        # The repeated last frame is still a valid reference for its sampled
        # hold duration. Pack layout places frame-valid bits in the final F slots.
        remaining = self.done_at()[:, None] - self.elapsed[:, None]
        edited_valid = (offsets[None, :] <= remaining).to(packet.dtype)
        packet[:, -env.cfg.tracking_frames :] = torch.where(
            (self.mode == ORIGINAL)[:, None], original[:, -env.cfg.tracking_frames :], edited_valid
        )
        self.cached_packet = packet
        return packet

    def done_at(self):
        end = self.length - 1
        forward_end = end + self.delay
        nominal = end + self.hold
        delayed = forward_end + self.hold
        return torch.where(
            self.mode == DELAYED_HOLD,
            delayed,
            torch.where(self.mode == RETURN_RELEASE, delayed + end - self.pause + 60, nominal),
        )

    def done(self):
        done = self.elapsed >= self.done_at()
        return done | ((self.mode == RETURN_RELEASE) & self.released & (self.release_age >= 15))

    def advance(self):
        cmd = self.cmd
        if cmd.sharpadex_full_pool is not None:
            cmd.sharpadex_full_pool.advance(cmd)
        self.elapsed += 1
        returning = (self.mode == RETURN_RELEASE) & ~self.released
        reverse_end = self.length - 1 + self.delay + self.hold + self.length - 1 - self.pause
        waiting_support = returning & (self.elapsed >= reverse_end)
        new_wait = waiting_support & ~self.waiting_started
        self.wait_starts += new_wait.sum()
        self.waiting_started |= waiting_support
        if waiting_support.any():
            from .contacts import read_support_contact

            support = read_support_contact(self.env)
            self.support_steps = torch.where(
                waiting_support & support,
                self.support_steps + 1,
                torch.zeros_like(self.support_steps),
            )
            newly_released = waiting_support & (self.support_steps >= 3)
            self.supported_releases += newly_released.sum()
            self.released |= newly_released
        timed_out = returning & (self.elapsed >= self.done_at()) & ~self.release_timed_out
        self.unsupported_returns += timed_out.sum()
        self.release_timed_out |= timed_out
        self.release_age += self.released.long()
        self.refresh()
