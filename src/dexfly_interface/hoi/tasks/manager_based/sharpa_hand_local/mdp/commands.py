"""SPIDER reference playback, and the wrist driver that goes with it.

`HAND_S0_TODO` P1 / v0.5 §1.1, §4.1. One term does two jobs that must stay
distinguishable:

* it **supplies the reference** the reward is written against -- hand pose,
  object pose, fingertip contact -- resampled onto the env's control rate;
* it **drives the wrist**, because in v0.5 the wrist is external context and not
  a policy output. System 0's action is the 22 finger targets and nothing else.

The wrist is driven through joint position targets on the 6 wrist joints, not by
writing the hand's pose. That distinction is load-bearing and this project has
measured the difference: replaying a reference by `write_joint_state_to_sim`
every frame -- teleport -- lifted the object 0.8 cm, while driving the same
reference through a controller lifted it 9.3 cm. Teleport is not dynamics, and a
grasp validated under teleport says nothing about one under contact.

Rate
----
SPIDER's rollout is 100 Hz (`sim_dt = 0.01`) and its kinematic reference is
12.5 Hz (`ref_dt = 0.08`). This env runs its policy at its own rate, so the
reference is indexed by **time**, not by frame count. The `frequency` field
inside `trajectory_kinematic.npz` is not used: it reads 50.0 on all 40 audited
sequences and would run every reference 4x too fast.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from .....data import find_sequences
from .....data.mixed_reference import load_reference as load_spider_sequence
from .....robots.constants import hand_joint_names
from .....robots.sharpa_floating import wrist_joint_names


class SpiderReferenceCommand(CommandTerm):
    """Plays a SPIDER episode: reference out, wrist driven."""

    cfg: SpiderReferenceCommandCfg

    def __init__(self, cfg: SpiderReferenceCommandCfg, env):
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.object: RigidObject = env.scene[cfg.object_name]
        super().__init__(cfg, env)

        sequences = self._resolve_sequences()
        episodes = [load_spider_sequence(p, expected_side=cfg.side) for p in sequences]
        if not episodes:
            raise ValueError(f"no SPIDER sequences under {cfg.data_root}")
        self.episodes = episodes
        self.table_grasp_approach = None
        if cfg.table_grasp_start_at_zero:
            import json

            self.table_grasp_approach = torch.tensor(
                [
                    bool(json.loads(Path(p).read_text()).get("table_grasp_approach_frames"))
                    for p in sequences
                ],
                device=self.device,
            )

        side = cfg.side
        self.hand_ids, _ = self.robot.find_joints(hand_joint_names(side), preserve_order=True)
        self.wrist_ids, _ = self.robot.find_joints(wrist_joint_names(side), preserve_order=True)

        # Stack the episodes onto a common time grid at the env's control rate.
        # Padding to the longest keeps a single tensor; `valid_steps` says where
        # each episode actually ends so a shorter one is not read past its data.
        self.dt = float(env.step_dt)
        grids = [self._to_control_grid(e) for e in episodes]
        self.n_steps = max(g["hand_q"].shape[0] for g in grids)
        self.valid_steps = torch.tensor(
            [g["hand_q"].shape[0] for g in grids], device=self.device, dtype=torch.long
        )
        self.ref_hand_ctrl = self._pad(grids, "hand_ctrl")  # (E, T, 22) sent
        self.ref_hand = self._pad(grids, "hand_q")  # (E, T, 22) achieved
        self.ref_wrist = self._pad(grids, "wrist")  # (E_demo, T, 6)
        self.ref_object_pos = self._pad(grids, "object_pos")
        self.ref_object_quat = self._pad(grids, "object_quat")

        self.achieved_hand_goals = None
        if cfg.achieved_targets_file:
            import json

            import numpy as np

            path = Path(cfg.achieved_targets_file)
            manifest = json.loads(path.read_text())
            if abs(manifest["dt_s"] - self.dt) > 1e-6:
                raise ValueError("achieved targets use another control rate")
            rows = []
            for episode, n in zip(episodes, self.valid_steps.cpu().tolist(), strict=False):
                key = f"{episode.source}/{episode.sequence}"
                with np.load(path.parent / manifest["records"][key]["file"]) as data:
                    achieved = data["achieved_q"]
                    row = achieved[:n].copy()
                    row[-1] = achieved[-1]
                rows.append(
                    torch.tensor(
                        np.pad(row, ((0, self.n_steps - n), (0, 0)), mode="edge"),
                        device=self.device,
                    )
                )
            self.achieved_hand_goals = torch.stack(rows)

        self._derive_sparse_command()
        self._load_contact_targets()
        self._load_interface_targets()

        self.env_episode = torch.arange(self.num_envs, device=self.device) % len(episodes)
        self.object_present = torch.tensor(
            [getattr(e, "object_present", True) for e in episodes],
            dtype=torch.bool,
            device=self.device,
        )[self.env_episode]
        self.time_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.held_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.held_step_target = torch.full(
            (self.num_envs,), cfg.hold_steps, dtype=torch.long, device=self.device
        )
        self.open_hand_reset = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.open_hand_pause_remaining = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.object_reset_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.spatial_yaw = torch.zeros(self.num_envs, device=self.device)
        self.spatial_applied_scale = torch.ones(self.num_envs, device=self.device)
        self.spatial_translation = torch.zeros(self.num_envs, 3, device=self.device)
        self.wrist_offset = torch.zeros(self.num_envs, 6, device=self.device)
        self.wrist_offset_age = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.wrist_offset_scale = torch.zeros(self.num_envs, device=self.device)
        self.spatial_pivot = self.ref_object_pos[self.env_episode, 0].clone()
        self.clock_paused = False
        self.external_command_mask = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.external_phase = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.external_seed = torch.zeros(self.num_envs, 22, device=self.device)
        self.external_height = torch.zeros(self.num_envs, 1, device=self.device)
        self.external_pose = torch.zeros(self.num_envs, 22, device=self.device)
        self.external_skill = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.external_tips = torch.zeros(self.num_envs, 5, 3, device=self.device)
        self.external_tip_mask = torch.zeros(self.num_envs, 5, dtype=torch.bool, device=self.device)
        self.external_roles = torch.zeros(self.num_envs, 5, dtype=torch.long, device=self.device)
        self.external_contact_points = torch.zeros(self.num_envs, 26, 3, device=self.device)
        self.external_contact_normals = torch.zeros_like(self.external_contact_points)
        self.external_contact_mask = torch.zeros(
            self.num_envs, 26, dtype=torch.bool, device=self.device
        )
        self._wrist_lag = torch.full(
            (self.num_envs,), cfg.wrist_lag_steps, dtype=torch.long, device=self.device
        )
        self.sharpadex_full_pool = None
        if cfg.sharpadex_full_pool:
            from .....data.sharpadex_full_pool import SharpaDexFullPool

            self.sharpadex_full_pool = SharpaDexFullPool(
                cfg.sharpadex_full_pool,
                sequences,
                self.num_envs,
                self.device,
                seed=cfg.sharpadex_full_pool_seed,
                coverage_path=cfg.sharpadex_full_pool_coverage,
            )

        keys = ["error_hand_q", "error_object_pos", "object_lift"]
        if cfg.spatial_curriculum_ramp_steps:
            keys += ["spatial_scale", "spatial_translation_xy_m", "spatial_yaw_abs_rad"]
        if cfg.wrist_offset_probability:
            keys += ["wrist_offset_scale", "wrist_offset_position_m", "wrist_offset_angle_rad"]
        for key in keys:
            self.metrics[key] = torch.zeros(self.num_envs, device=self.device)

        print(
            f"[SpiderReferenceCommand] {len(episodes)} episode(s), "
            f"{self.n_steps} control steps @ {1.0 / self.dt:.1f} Hz "
            f"(native source timelines retained; per-episode control resampling)"
        )

        # Say out loud whether the wrist is perturbed. Lag and jitter default to
        # ON, so a measurement script that forgets to pin them measures a
        # perturbed environment and reports it as nominal -- with no error, just
        # a plausible-looking wrong number. That has happened in four scripts
        # already. Printing it turns a silent contamination into something
        # visible in the run's own log.
        _pert = []
        if cfg.wrist_lag_max > 0:
            _pert.append(f"lag sampled 0-{cfg.wrist_lag_max} steps/env")
        elif cfg.wrist_lag_steps > 0:
            _pert.append(f"lag {cfg.wrist_lag_steps} steps")
        if cfg.wrist_noise > 0.0:
            _pert.append(f"jitter {1000 * cfg.wrist_noise:.0f} mm")
        if cfg.hold_steps > 0:
            _pert.append(f"hold +{cfg.hold_steps} steps")
        print(
            "[SpiderReferenceCommand] WRIST "
            + ("PERTURBED: " + ", ".join(_pert) if _pert else "nominal (no lag, no jitter)")
            + "  -- pin wrist_lag_steps/wrist_lag_max/wrist_noise to 0 "
            "in any script that reports a nominal number"
        )

    # ------------------------------------------------------------------ setup

    def _resolve_sequences(self) -> list[Path]:
        if self.cfg.sequences:
            return [Path(p) for p in self.cfg.sequences]
        import os

        source = self.cfg.source or os.environ.get("SHARPA_SOURCE", "dexycb_lifted")
        found = find_sequences(self.cfg.data_root, source, self.cfg.side)
        # Same filter and same order as the scene's asset list, or episode k and
        # asset k are different sequences. A sequence without `task_info.json`
        # has no object mesh, so it cannot be spawned and must not be an episode
        # either -- `dl_spider.py` fetches trajectories only, and 35 of the 40
        # local sequences had no assets until `dl_assets.py` was run over all.
        found = [p for p in found if (p / "task_info.json").is_file()]
        return found[: self.cfg.max_episodes] if self.cfg.max_episodes else found

    def _to_control_grid(self, episode) -> dict[str, torch.Tensor]:
        """Reference onto the env's control grid, indexed by time not by frame.

        Deliberately NOT called `_resample`: `CommandTerm` already defines
        `_resample(env_ids)` and calls it from `reset()`. Overriding it with a
        different signature made the base class hand this method an env-id
        tensor, which failed on `episode.time` -- loudly here, but the same
        collision on a method the base only calls sometimes would not.
        """
        import numpy as np

        duration = float(episode.time[-1])
        if self.cfg.original_clock_grid:
            start = float(episode.time[0])
            n = max(2, int(np.ceil((duration - start) / self.dt)) + 1)
            want = np.minimum(start + np.arange(n) * self.dt, duration)
        else:
            n = max(2, int(round(duration / self.dt)))
            want = np.linspace(float(episode.time[0]), duration, n)

        def interp(values: np.ndarray) -> torch.Tensor:
            out = np.stack(
                [np.interp(want, episode.time, values[:, i]) for i in range(values.shape[1])],
                axis=-1,
            )
            return torch.tensor(out, dtype=torch.float32, device=self.device)

        if episode.source in ("quick_hoi", "dexcanvas", "dexterhand", "grab"):
            from scipy.spatial.transform import Rotation, Slerp

            xyzw = Slerp(episode.time, Rotation.from_quat(episode.object_quat[:, [1, 2, 3, 0]]))(
                want
            ).as_quat()
            quat = torch.tensor(xyzw[:, [3, 0, 1, 2]], dtype=torch.float32, device=self.device)
        else:
            quat = interp(episode.object_quat)
        quat = quat / quat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return {
            # TWO references, for two different roles.
            #
            # `hand_ctrl` is what SPIDER SENT: the applied command, not the raw
            # one, since 16% of raw components sit outside `ctrlrange` and
            # MuJoCo clamps them first. This is what an open-loop replay drives
            # the action with, because an action IS a command.
            #
            # `hand_q` is what SPIDER ACHIEVED. Under a position servo the grip
            # force is proportional to (command - position), so these two differ
            # by exactly the squeeze: 0.053 rad early in the episode, 0.096 once
            # the grasp loads, 0.405 rad on `thumb_IP`.
            #
            # The REWARD must use `hand_q`. Written against `hand_ctrl` it asks
            # the policy to reach a configuration the object is physically in
            # the way of, and the cheapest way to satisfy that is to stop
            # touching the object -- a free finger reaches its target, a finger
            # pressing on a can lags behind it. Measured: at weight 6.0 the
            # policy drove that error to 0.059 rad, BETTER than the open-loop
            # replay's own 0.079, while lifting 5 mm instead of 35 cm. It had
            # learned to stop squeezing.
            "hand_ctrl": interp(episode.hand_ctrl_applied),
            "hand_q": interp(episode.hand_q),
            "wrist": interp(episode.wrist_ctrl),
            "object_pos": interp(episode.object_pos),
            "object_quat": quat,
        }

    def _pad(self, grids: list[dict], key: str) -> torch.Tensor:
        width = grids[0][key].shape[-1]
        out = torch.zeros(len(grids), self.n_steps, width, device=self.device)
        for i, grid in enumerate(grids):
            data = grid[key]
            out[i, : data.shape[0]] = data
            out[i, data.shape[0] :] = data[-1]  # hold the last frame
        return out

    # ------------------------------------------------------------------ sparse command

    N_PHASES = 4
    """reach / close / lift / hold. See `_derive_sparse_command`.

    `hold` is nearly empty in dexycb_lifted and that is a property of the DATA,
    not of the labelling: the peak lift lands on frame 51-52 of 53, because
    SPIDER's rollouts stop at the top of the lift. So the label has three useful
    values here. A real hold phase needs references that keep holding -- v0.5's
    W0 hold criterion cannot be evaluated on this source at all, which is worth
    knowing before anyone measures a hold window against it."""

    def _derive_sparse_command(self) -> None:
        """The SPARSE command: phase, grasp seed, target height (v0.5 P3).

        Stage A hands the actor the dense reference, which makes "can it do the
        task" and "can it copy a trajectory" indistinguishable. P3 replaces that
        with three things a caller could actually supply at run time:

        * `phase`   -- where in the skill we are, as a 4-way label
        * `q_seed`  -- the 22-D hand pose the reference is in when the object
                       leaves the plate, i.e. WHICH GRASP, not how to get there
        * `target_lift` -- how high, one scalar

        All three are derived from the reference here rather than hand-labelled,
        so they cannot disagree with it. Deliberately NOT included: the episode
        index. It would let the policy look the trajectory up instead of using
        the command, which is the exact thing P3 exists to rule out.
        """
        lift = self.ref_object_pos[..., 2] - self.ref_object_pos[:, :1, 2]  # (E, T)
        peak = lift.argmax(dim=1)  # (E,)
        self.target_lift = lift.max(dim=1).values  # (E,)

        # Closure: the reference's own finger flexion crossing half its range.
        flex = self.ref_hand.mean(dim=-1)  # (E, T)
        lo = flex.min(dim=1, keepdim=True).values
        hi = flex.max(dim=1, keepdim=True).values
        closed = flex >= lo + 0.5 * (hi - lo)
        t_close = torch.argmax(closed.int(), dim=1)

        # Lift-off: the first frame the object is 2 cm above where it started.
        off = lift > 0.02
        has_off = off.any(dim=1)
        t_lift = torch.where(has_off, torch.argmax(off.int(), dim=1), peak)

        steps = torch.arange(self.n_steps, device=self.device).unsqueeze(0)  # (1, T)
        phase = torch.zeros(len(self.episodes), self.n_steps, dtype=torch.long, device=self.device)
        phase = torch.where(steps >= t_close.unsqueeze(1), 1, phase)
        phase = torch.where(steps >= t_lift.unsqueeze(1), 2, phase)
        phase = torch.where(steps >= peak.unsqueeze(1), 3, phase)
        self.ref_phase = phase  # (E, T)

        # The grasp shape, read at lift-off.
        self.q_seed = self.ref_hand[
            torch.arange(len(self.episodes), device=self.device), t_lift
        ]  # (E, 22)

        print(
            f"[SpiderReferenceCommand] sparse command: phase boundaries "
            f"close={t_close.tolist()[:4]} lift={t_lift.tolist()[:4]} "
            f"peak={peak.tolist()[:4]} of {self.n_steps}; "
            f"target lift {100 * self.target_lift.mean():.1f} cm mean"
        )

    def _load_contact_targets(self) -> None:
        """Per-episode contact duty per link, from `audit/reference_contacts.json`.

        Measured by replaying each reference (`scripts/data/record_reference_contacts.py`)
        because SPIDER logs no contacts. Absent the file the target is all-zeros
        and `contact_pattern` scores nothing, which is visible rather than silent.
        """
        import json
        import os
        from pathlib import Path

        from ..hand_local_env_cfg import CONTACT_BODIES, episode_key

        self.contact_bodies = list(CONTACT_BODIES)

        if not self.cfg.use_contact_labels:
            self.contact_target = None
            return

        # Bootstrap escape. `record_reference_contacts.py` has to BUILD this env
        # in order to produce the file this method loads, so without a way out
        # the two deadlock -- which they did the moment the link set grew from
        # 12 to 26 and the existing file no longer covered it. The recorder
        # drives the env open-loop and never reads the contact reward, so an
        # all-zero target is harmless there and nowhere else: any training run
        # that sets this would get a reward term that always scores zero.
        if os.environ.get("SHARPA_SKIP_CONTACT_TARGETS") == "1":
            self.contact_target = torch.zeros(
                len(self.episodes), len(self.contact_bodies), device=self.device
            )
            print(
                "[SpiderReferenceCommand] contact targets SKIPPED "
                "(SHARPA_SKIP_CONTACT_TARGETS=1); `contact_pattern` scores 0"
            )
            return
        # Per-source file when one exists, so a derived source (rollouts
        # rewritten as references) does not silently fall back to the dexycb
        # patterns, which name different sequences entirely.
        source = os.environ.get("SHARPA_SOURCE", "dexycb_lifted")
        names = ([f"reference_contacts_{source}.json"] if source != "dexycb_lifted" else []) + [
            "reference_contacts.json"
        ]
        explicit = self.cfg.contact_targets_file
        path = Path(explicit) if explicit else None
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
        for d in () if explicit else Path(__file__).resolve().parents:
            for fname in names:
                candidate = d / "audit" / fname
                if candidate.is_file():
                    path = candidate
                    break
            if path:
                break
        if path is None:
            raise FileNotFoundError(
                "audit/reference_contacts.json not found. Build it with "
                "scripts/data/record_reference_contacts.py -- without it the contact "
                "reward has no reference pattern to match."
            )
        data = json.loads(path.read_text())
        patterns = data["patterns"]
        missing = [episode_key(e) for e in self.episodes if episode_key(e) not in patterns]
        if missing:
            raise KeyError(
                f"no recorded contact pattern for {missing[:3]} "
                f"({len(missing)} of {len(self.episodes)}); re-run the recorder"
            )
        rows = [[patterns[episode_key(e)][b] for b in self.contact_bodies] for e in self.episodes]
        self.contact_target = torch.tensor(rows, dtype=torch.float32, device=self.device)

        used = (self.contact_target > 0.2).sum(dim=1).float()
        print(
            f"[SpiderReferenceCommand] contact targets over {len(self.contact_bodies)} "
            f"links: {used.mean():.1f} engaged per reference on average "
            f"(min {int(used.min())}, max {int(used.max())})"
        )

    @property
    def contact_reference(self) -> torch.Tensor:
        """(E, n_links) the duty the reference sustains on each link."""
        return self.contact_target[self.env_episode]

    @property
    def phase(self) -> torch.Tensor:
        """(E,) current phase label, 0..3."""
        reference = self.ref_phase[self.env_episode, self.time_step]
        return torch.where(self.external_command_mask, self.external_phase, reference)

    @property
    def phase_onehot(self) -> torch.Tensor:
        return torch.nn.functional.one_hot(self.phase, self.N_PHASES).float()

    @property
    def grasp_seed(self) -> torch.Tensor:
        """(E, 22) the grasp shape for this episode. Constant within an episode."""
        mask = self.external_command_mask[:, None] & (self.cfg.interface == "sparse")
        return torch.where(mask, self.external_seed, self.q_seed[self.env_episode])

    @property
    def target_height(self) -> torch.Tensor:
        """(E, 1) how high to lift, in metres."""
        return torch.where(
            self.external_command_mask[:, None],
            self.external_height,
            self.target_lift[self.env_episode].unsqueeze(-1),
        )

    @property
    def hand_pose_target(self) -> torch.Tensor:
        """Explicit pose command; reference generates training labels only."""
        return torch.where(
            self.external_command_mask[:, None], self.external_pose, self.hand_reference
        )

    def set_external_command(
        self, *, phase, goal_height, q_seed=None, hand_pose=None, env_ids=None, **spatial_payload
    ):
        """Supply batched commands independently of the reference clock.

        phase: (N,), goal_height: (N,1), optional poses: (N,22).
        A command remains active until replaced or that environment resets.
        The wrist driver and privileged training reference remain independent.
        """
        ids = (
            torch.arange(self.num_envs, device=self.device)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self.device)
        )
        if ids.ndim != 1 or not bool(torch.isfinite(ids).all()):
            raise ValueError("env_ids must be a finite one-dimensional list")
        if bool(((ids != ids.long()) | (ids < 0) | (ids >= self.num_envs)).any()):
            raise ValueError("env_ids must be integer indices within this environment batch")
        ids = ids.long()
        if ids.unique().numel() != ids.numel():
            raise ValueError("env_ids must not contain duplicates")
        from dexfly_interface.hoi.benchmark.commands import validate_command

        values = validate_command(
            self.cfg.interface,
            len(ids),
            self.device,
            phase=phase,
            goal_height=goal_height,
            q_seed=q_seed,
            hand_pose=hand_pose,
            **spatial_payload,
        )
        # Validate before mutating, so a malformed request cannot partially
        # replace an active command.
        buffers = {
            "phase": self.external_phase,
            "goal_height": self.external_height,
            "q_seed": self.external_seed,
            "hand_pose": self.external_pose,
            "skill_id": self.external_skill,
            "fingertips": self.external_tips,
            "fingertip_mask": self.external_tip_mask,
            "finger_roles": self.external_roles,
            "contact_points": self.external_contact_points,
            "contact_normals": self.external_contact_normals,
            "contact_mask": self.external_contact_mask,
        }
        for name, value in values.items():
            buffers[name][ids] = value
        self.external_command_mask[ids] = True

    def _load_interface_targets(self):
        if self.cfg.interface not in ("skill_id", "fingertips", "contact"):
            return
        import json
        from pathlib import Path

        from dexfly_interface.hoi.benchmark.commands import (
            CONTACT_LINKS,
            validate_command,
        )

        from ..hand_local_env_cfg import episode_key

        path = Path(self.cfg.interface_targets_file)
        data = json.loads(path.read_text())
        if tuple(data["contact_links"]) != CONTACT_LINKS:
            raise ValueError("interface target contact-link order differs from the command order")
        records = [data["records"][episode_key(e)] for e in self.episodes]
        fields = {
            "skill_id": "skill_id",
            "fingertips": "fingertips_object",
            "fingertip_mask": "fingertip_mask",
            "finger_roles": "finger_roles",
            "contact_points": "contact_points_object",
            "contact_normals": "contact_normals_object",
            "contact_mask": "contact_mask",
        }
        payload = {name: [r[key] for r in records] for name, key in fields.items()}
        self.interface_targets = validate_command(
            self.cfg.interface,
            len(records),
            self.device,
            phase=torch.zeros(len(records), device=self.device),
            goal_height=self.target_lift[:, None],
            **payload,
        )

    def interface_payload(self, name):
        """Current caller command or episode-level training target."""
        buffers = {
            "skill_id": self.external_skill,
            "fingertips": self.external_tips,
            "fingertip_mask": self.external_tip_mask,
            "finger_roles": self.external_roles,
            "contact_points": self.external_contact_points,
            "contact_normals": self.external_contact_normals,
            "contact_mask": self.external_contact_mask,
        }
        value = self.interface_targets[name][self.env_episode]
        mask = self.external_command_mask.reshape((self.num_envs,) + (1,) * (value.ndim - 1))
        return torch.where(mask, buffers[name], value)

    def oracle_command(self):
        """Training/reference oracle caller; never needed by exported inference."""
        payload = {
            "phase": self.ref_phase[self.env_episode, self.time_step],
            "goal_height": self.target_lift[self.env_episode, None],
        }
        if self.cfg.interface == "sparse":
            payload["q_seed"] = self.q_seed[self.env_episode]
        elif self.cfg.interface == "hand_pose":
            payload["hand_pose"] = self.hand_reference
        elif self.cfg.interface in ("skill_id", "fingertips", "contact"):
            fields = {
                "skill_id": ("skill_id",),
                "fingertips": ("fingertips", "fingertip_mask", "finger_roles"),
                "contact": ("contact_points", "contact_normals", "contact_mask"),
            }[self.cfg.interface]
            payload.update(
                {name: self.interface_targets[name][self.env_episode] for name in fields}
            )
        return payload

    # ------------------------------------------------------------------ interface

    @property
    def command(self) -> torch.Tensor:
        """The policy-visible part. Stage A gives the dense hand reference."""
        return self.ref_hand[self.env_episode, self.time_step]

    def _index(self, key: torch.Tensor) -> torch.Tensor:
        return key[self.env_episode, self.time_step]

    @property
    def hand_reference(self) -> torch.Tensor:
        """What the reference ACHIEVED. Reward and actor observation use this."""
        editor = getattr(self, "button_reference_editor", None)
        if editor is not None and editor.hand is not None:
            return editor.hand
        return self._index(self.ref_hand)

    @property
    def hand_command(self) -> torch.Tensor:
        """What the reference SENT. Open-loop replay drives the action with this."""
        editor = getattr(self, "button_reference_editor", None)
        if editor is not None and editor.hand is not None:
            return editor.hand
        return self._index(self.ref_hand_ctrl)

    @property
    def object_reference_pos(self) -> torch.Tensor:
        editor = getattr(self, "button_reference_editor", None)
        if editor is not None and editor.object_pos is not None:
            return editor.object_pos
        return self.spatial_position(self._index(self.ref_object_pos))

    @property
    def object_reference_quat(self) -> torch.Tensor:
        editor = getattr(self, "button_reference_editor", None)
        if editor is not None and editor.object_quat is not None:
            return editor.object_quat
        return self.spatial_orientation(self._index(self.ref_object_quat))

    @property
    def wrist_reference(self) -> torch.Tensor:
        editor = getattr(self, "button_reference_editor", None)
        if editor is not None and editor.wrist is not None:
            return editor.wrist
        return self.spatial_wrist(self._index(self.ref_wrist))

    def spatial_position(self, position, ids=None):
        if not any(self.cfg.spatial_translation_m) and not self.cfg.spatial_yaw_rad:
            return position
        ids = slice(None) if ids is None else ids
        from dexfly_interface.hoi.system0_v1.spatial_augmentation import (
            transform_position,
        )

        return transform_position(
            position, self.spatial_pivot[ids], self.spatial_translation[ids], self.spatial_yaw[ids]
        )

    def spatial_orientation(self, quaternion, ids=None):
        if not self.cfg.spatial_yaw_rad:
            return quaternion
        ids = slice(None) if ids is None else ids
        from dexfly_interface.hoi.system0_v1.spatial_augmentation import (
            transform_orientation,
        )

        return transform_orientation(quaternion, self.spatial_yaw[ids])

    def spatial_wrist(self, wrist, ids=None):
        if not any(self.cfg.spatial_translation_m) and not self.cfg.spatial_yaw_rad:
            return wrist
        ids = slice(None) if ids is None else ids
        from dexfly_interface.hoi.system0_v1.spatial_augmentation import (
            transform_wrist,
        )

        return transform_wrist(
            wrist, self.spatial_pivot[ids], self.spatial_translation[ids], self.spatial_yaw[ids]
        )

    @property
    def at_last_frame(self) -> torch.Tensor:
        editor = getattr(self, "button_training_editor", None)
        if editor is not None:
            return editor.done()
        return (self.time_step >= (self.valid_steps[self.env_episode] - 1)) & (
            self.held_steps >= self.held_step_target
        )

    # ------------------------------------------------------------------ term hooks

    def _resample_command(self, env_ids: Sequence[int]):
        ids = torch.as_tensor(env_ids, device=self.device)
        if ids.numel() == 0:
            return
        self.held_steps[ids] = 0
        if self.cfg.hold_steps_max > self.cfg.hold_steps:
            self.held_step_target[ids] = torch.randint(
                self.cfg.hold_steps, self.cfg.hold_steps_max + 1, (len(ids),), device=self.device
            )
        else:
            self.held_step_target[ids] = self.cfg.hold_steps
        self.external_command_mask[ids] = False
        if self.sharpadex_full_pool is not None:
            self.sharpadex_full_pool.refresh(self, ids)

        if self.cfg.wrist_lag_max > 0:
            self._wrist_lag[ids] = torch.randint(
                self.cfg.wrist_lag_steps, self.cfg.wrist_lag_max + 1, ids.shape, device=self.device
            )

        if self.cfg.random_start:
            # Reference state initialisation. Start each episode at a random
            # point ALONG the reference, so a reset can land mid-grasp.
            #
            # This is an exploration fix, and the measurement that called for it
            # is unambiguous: scored under this env's own reward, the open-loop
            # replay totals 19.255 and a trained policy totals 13.037, with the
            # replay ahead on EVERY term (hand_tracking 10.2 vs 9.2, lift 1.13
            # vs 0.04, contact 1.32 vs 0.30). The reward already prefers the
            # demonstration by a wide margin -- what failed was finding it. From
            # frame 0 the policy must discover a whole approach-and-close before
            # any of the grasp reward exists, and it never did: 0.5 cm of lift
            # after 840 iterations against 35.2 cm for the replay.
            #
            # Nothing about the action space, the reward or what Stage A claims
            # changes; only the reset distribution does. EVALUATION MUST SET
            # `random_start=False`, or the lift numbers stop being comparable --
            # an episode begun mid-grasp has less of the lift left to do.
            limit = (
                (self.valid_steps[self.env_episode[ids]].float() * self.cfg.random_start_max_frac)
                .long()
                .clamp(min=1)
            )
            curriculum_steps = getattr(self.cfg, "initialization_curriculum_steps", 0)
            low = torch.zeros_like(limit)
            if curriculum_steps:
                progress = min(
                    (
                        self._env.common_step_counter
                        + getattr(self.cfg, "initialization_curriculum_offset_steps", 0)
                    )
                    / curriculum_steps,
                    1.0,
                )
                fraction = getattr(self.cfg, "initialization_start_fraction", 0.3) * (1 - progress)
                low = (
                    (self.valid_steps[self.env_episode[ids]].float() * fraction)
                    .long()
                    .minimum(limit - 1)
                )
            self.time_step[ids] = (
                low + (torch.rand(ids.shape, device=self.device) * (limit - low)).long()
            )
        else:
            self.time_step[ids] = 0
        if self.sharpadex_full_pool is not None:
            self.time_step[ids[self.sharpadex_full_pool.env_is_dynamic[ids]]] = 0
        if self.table_grasp_approach is not None:
            self.time_step[ids[self.table_grasp_approach[self.env_episode[ids]]]] = 0
        self.open_hand_reset[ids] = False
        self.open_hand_pause_remaining[ids] = 0
        if self.cfg.open_hand_reset_probability > 0:
            eligible = self.object_present[ids] & (self.target_lift[self.env_episode[ids]] >= 0.02)
            selected = eligible & (
                torch.rand(len(ids), device=self.device) < self.cfg.open_hand_reset_probability
            )
            open_ids = ids[selected]
            self.open_hand_reset[open_ids] = True
            self.open_hand_pause_remaining[open_ids] = self.cfg.open_hand_reset_pause_steps
            self.time_step[open_ids] = 0
        from dexfly_interface.hoi.system0_v1.spatial_augmentation import (
            spatial_curriculum_scale,
        )

        scale = spatial_curriculum_scale(
            self._env.common_step_counter + self.cfg.spatial_curriculum_offset_steps,
            self.cfg.spatial_curriculum_start_steps,
            self.cfg.spatial_curriculum_ramp_steps,
        )
        self.spatial_curriculum_scale = scale
        self.spatial_applied_scale[ids] = scale
        amplitude = tuple(x * scale for x in self.cfg.spatial_translation_m)
        self.spatial_translation[ids] = (
            torch.rand((len(ids), 3), device=self.device) * 2 - 1
        ) * torch.tensor(amplitude, device=self.device)
        self.spatial_yaw[ids] = (
            (torch.rand(len(ids), device=self.device) * 2 - 1) * self.cfg.spatial_yaw_rad * scale
        )
        if self.cfg.wrist_offset_probability:
            from dexfly_interface.hoi.system0_v1.wrist_offset import (
                sample_wrist_offset,
            )

            wrist_scale = spatial_curriculum_scale(
                self._env.common_step_counter + self.cfg.wrist_offset_curriculum_offset_steps,
                self.cfg.wrist_offset_curriculum_start_steps,
                self.cfg.wrist_offset_curriculum_ramp_steps,
            )
            self.wrist_offset_scale[ids] = wrist_scale
            self.wrist_offset[ids] = sample_wrist_offset(
                len(ids),
                self.cfg.wrist_offset_translation_m,
                self.cfg.wrist_offset_rotation_rad,
                wrist_scale,
                self.cfg.wrist_offset_probability,
                device=self.device,
            )
            self.wrist_offset_age[ids] = 0
        editor = getattr(self, "button_training_editor", None)
        if editor is not None:
            editor.prepare_reset(ids)
            if hasattr(self, "wrist_slow_drift"):
                self.wrist_slow_drift[ids] = 0
        self._reset_to_reference(ids)
        if editor is not None:
            editor.after_reset()

    def _reset_to_reference(self, ids: torch.Tensor) -> None:
        """Place hand, wrist and object at the frame this env starts on.

        The ACHIEVED hand pose, not the command: the command is a target the
        object is in the way of, so writing it as a joint state would start the
        episode with the fingers inside the can.
        """
        episode = self.env_episode[ids]
        frame = self.time_step[ids]
        joint_pos = self.robot.data.default_joint_pos[ids].clone()
        hand = self.ref_hand[episode, frame]
        if self.cfg.clamp_reset_hand_pose:
            bounds = self.robot.data.soft_joint_pos_limits[ids][:, self.hand_ids]
            hand = hand.clamp(bounds[..., 0], bounds[..., 1])
        if self.open_hand_reset[ids].any():
            bounds = self.robot.data.soft_joint_pos_limits[ids][:, self.hand_ids]
            open_hand = torch.zeros_like(hand).clamp(bounds[..., 0], bounds[..., 1])
            hand = torch.where(self.open_hand_reset[ids, None], open_hand, hand)
        if getattr(self.cfg, "real_hand_joint_limits", False):
            from dexfly_interface.hoi.deploy.cluster_student import REAL_LIMITS

            real_bounds = torch.as_tensor(REAL_LIMITS, device=self.device)
            hand = hand.clamp(real_bounds[:, 0], real_bounds[:, 1])
        joint_pos[:, self.hand_ids] = hand
        joint_pos[:, self.wrist_ids] = self.spatial_wrist(self.ref_wrist[episode, frame], ids)
        joint_vel = torch.zeros_like(joint_pos)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=ids)
        # Reset actuator targets with the state before the first physics step.
        # The command manager supplies the next wrist target only after that step.
        self.robot.set_joint_position_target(joint_pos, env_ids=ids)

        root = self.object.data.default_root_state[ids].clone()
        root[:, 0:3] = (
            self.spatial_position(self.ref_object_pos[episode, frame], ids)
            + self._env.scene.env_origins[ids]
        )
        root[:, 3:7] = self.spatial_orientation(self.ref_object_quat[episode, frame], ids)
        root[:, 7:] = 0.0

        # Reset perturbation (v0.5 P4). It belongs HERE, not in an event term:
        # `event_manager.apply(mode="reset")` runs BEFORE `command_manager.reset`
        # in `_reset_idx`, so an event that moves the object is overwritten by
        # the two lines above and the randomisation silently does nothing.
        from dexfly_interface.hoi.system0_v1.spatial_augmentation import (
            spatial_curriculum_scale,
        )

        noise_scale = spatial_curriculum_scale(
            self._env.common_step_counter + self.cfg.object_noise_curriculum_offset_steps,
            self.cfg.object_noise_curriculum_start_steps,
            self.cfg.object_noise_curriculum_ramp_steps,
        )
        self.object_reset_curriculum_scale = noise_scale
        position_noise = self.cfg.object_pos_noise * noise_scale
        yaw_noise = self.cfg.object_yaw_noise * noise_scale
        perturb_active = None
        if position_noise > 0.0:
            from dexfly_interface.hoi.benchmark.hand_reset_augmentation import (
                planar_object_reset_offsets,
            )

            d = planar_object_reset_offsets(len(ids), position_noise, 1.0, self.device)
            if self.cfg.object_pos_noise_probability < 1.0:
                perturb_active = (
                    torch.rand(len(ids), device=self.device) < self.cfg.object_pos_noise_probability
                )
                d *= perturb_active[:, None]
            root[:, 0:3] += d
        if yaw_noise > 0.0:
            if perturb_active is None and self.cfg.object_pos_noise_probability < 1.0:
                perturb_active = (
                    torch.rand(len(ids), device=self.device) < self.cfg.object_pos_noise_probability
                )
            yaw = (torch.rand(len(ids), device=self.device) * 2 - 1) * yaw_noise
            if perturb_active is not None:
                yaw *= perturb_active
            c, sn = torch.cos(yaw / 2), torch.sin(yaw / 2)
            q = root[:, 3:7]
            root[:, 3:7] = torch.stack(
                [
                    q[:, 0] * c - q[:, 3] * sn,
                    q[:, 1] * c - q[:, 2] * sn,
                    q[:, 2] * c + q[:, 1] * sn,
                    q[:, 3] * c + q[:, 0] * sn,
                ],
                dim=-1,
            )
        self.object_reset_active[ids] = (
            perturb_active
            if perturb_active is not None
            else bool(position_noise > 0 or yaw_noise > 0)
        )

        self.object.write_root_state_to_sim(root, env_ids=ids)
        from dexfly_interface.hoi.system0_v1.auxiliary_objects import (
            reset_auxiliary_objects,
        )

        reset_auxiliary_objects(self, ids)

    def _update_command(self):
        editor = getattr(self, "button_training_editor", None)
        if editor is not None:
            editor.advance()
            target = self.wrist_reference
            if self.cfg.wrist_offset_probability:
                from dexfly_interface.hoi.system0_v1.wrist_offset import (
                    apply_wrist_offset,
                )

                target = apply_wrist_offset(
                    target,
                    self.wrist_offset,
                    self.wrist_offset_age,
                    self.cfg.wrist_offset_episode_ramp_steps,
                )
                self.wrist_offset_age += 1
            if not hasattr(self, "wrist_slow_drift"):
                self.wrist_slow_drift = torch.zeros((self.num_envs, 3), device=self.device)
            self.wrist_slow_drift.mul_(0.995).add_(torch.randn_like(self.wrist_slow_drift) * 0.0002)
            self.wrist_slow_drift.clamp_(-0.005, 0.005)
            target = target.clone()
            target[:, :3] += self.wrist_slow_drift
            self.robot.set_joint_position_target(target, joint_ids=self.wrist_ids)
            return
        if self.clock_paused:
            # Evaluation warm-up: support settles at the current wrist target
            # through normal actuators, without consuming reference frames.
            self.robot.set_joint_position_target(self.wrist_reference, joint_ids=self.wrist_ids)
            return
        if self.sharpadex_full_pool is not None:
            self.sharpadex_full_pool.advance(self)
        at_end = self.time_step >= (self.valid_steps[self.env_episode] - 1)
        self.held_steps = torch.where(
            at_end, self.held_steps + 1, torch.zeros_like(self.held_steps)
        )
        paused = self.open_hand_pause_remaining > 0
        self.open_hand_pause_remaining.clamp_(min=0)
        self.open_hand_pause_remaining -= paused.long()
        self.time_step = torch.where(
            paused,
            self.time_step,
            torch.minimum(self.time_step + 1, self.valid_steps[self.env_episode] - 1),
        )
        # Drive the wrist. A position target through the actuator, never a state
        # write -- see the module docstring on teleport.
        #
        # v0.5 P5's gate is that this same System 0 works as a hand module inside
        # an arm-hand stack. Here the wrist follows the recorded path exactly; a
        # real arm will not. `wrist_lag_steps` and `wrist_noise` make the wrist
        # imperfect in the two ways an arm controller is -- it trails its target,
        # and it jitters -- so the hand policy can be measured against a wrist it
        # does not control. P4 perturbed the object, the friction and the mass,
        # and left this dimension untouched.
        target = self.wrist_reference
        if self.cfg.wrist_lag_steps > 0 or self.cfg.wrist_lag_max > 0:
            # PER ENV, sampled at reset. A single global lag would let the policy
            # learn one compensation instead of coping with a range, which is the
            # whole point -- a real arm's lag is not a constant the hand knows.
            lagged = (self.time_step - self._wrist_lag).clamp(min=0)
            target = self.spatial_wrist(self.ref_wrist[self.env_episode, lagged])
        if self.cfg.wrist_noise > 0.0:
            noise = torch.randn_like(target) * self.cfg.wrist_noise
            # Rotation in rad and translation in m are not the same units; scale
            # the angular part so one knob means a comparable disturbance.
            noise[:, 3:] *= self.cfg.wrist_noise_angular_scale
            target = target + noise
        if self.cfg.wrist_offset_probability:
            from dexfly_interface.hoi.system0_v1.wrist_offset import (
                apply_wrist_offset,
            )

            target = apply_wrist_offset(
                target,
                self.wrist_offset,
                self.wrist_offset_age,
                self.cfg.wrist_offset_episode_ramp_steps,
            )
            self.wrist_offset_age += 1
        self.robot.set_joint_position_target(target, joint_ids=self.wrist_ids)

    def _update_metrics(self):
        if self.cfg.wrist_offset_probability:
            self.metrics["wrist_offset_scale"] = self.wrist_offset_scale.clone()
            self.metrics["wrist_offset_position_m"] = self.wrist_offset[:, :3].norm(dim=-1)
            self.metrics["wrist_offset_angle_rad"] = self.wrist_offset[:, 3:].norm(dim=-1)
        if self.cfg.spatial_curriculum_ramp_steps:
            self.metrics["spatial_scale"] = self.spatial_applied_scale.clone()
            self.metrics["spatial_translation_xy_m"] = self.spatial_translation[:, :2].norm(dim=-1)
            self.metrics["spatial_yaw_abs_rad"] = self.spatial_yaw.abs()
        hand_q = self.robot.data.joint_pos[:, self.hand_ids]
        self.metrics["error_hand_q"] = (hand_q - self.hand_reference).abs().mean(dim=-1)
        object_pos = self.object.data.root_pos_w - self._env.scene.env_origins
        self.metrics["error_object_pos"] = (object_pos - self.object_reference_pos).norm(
            dim=-1
        ) * self.object_present.float()
        start = self.ref_object_pos[self.env_episode, 0, 2]
        self.metrics["object_lift"] = (object_pos[:, 2] - start) * self.object_present.float()

    def _set_debug_vis_impl(self, debug_vis: bool):
        return


@configclass
class SpiderReferenceCommandCfg(CommandTermCfg):
    class_type: type = SpiderReferenceCommand
    sharpadex_full_pool: str | None = None
    sharpadex_full_pool_seed: int = 42
    sharpadex_full_pool_coverage: str | None = None
    spatial_translation_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    spatial_yaw_rad: float = 0.0
    spatial_curriculum_start_steps: int = 0
    spatial_curriculum_ramp_steps: int = 0
    spatial_curriculum_offset_steps: int = 0
    wrist_offset_translation_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wrist_offset_rotation_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wrist_offset_probability: float = 0.0
    wrist_offset_episode_ramp_steps: int = 30
    wrist_offset_curriculum_start_steps: int = 0
    wrist_offset_curriculum_ramp_steps: int = 0
    wrist_offset_curriculum_offset_steps: int = 0
    interface: str = "sparse"
    interface_targets_file: str = "audit/system0_interface_targets.json"
    use_contact_labels: bool = True
    trajectory_reference_only: bool = False
    contact_targets_file: str | None = None
    achieved_targets_file: str | None = None

    asset_name: str = "robot"
    object_name: str = "object"
    side: str = "right"

    data_root: str = "/data/spider_sharpa"
    source: str | None = None
    """Defaults to `SHARPA_SOURCE` (or dexycb_lifted) at resolution time."""
    sequences: list[str] = []
    """Explicit sequence directories. Overrides `source` / `max_episodes`."""

    max_episodes: int = 1
    """Stage A is one trajectory (v0.5 §4.1). Raise for Stage B."""

    clamp_reset_hand_pose: bool = False
    """Use joint-limit-valid achieved poses for physical contact training resets."""

    table_grasp_start_at_zero: bool = False
    random_start: bool = False
    """Reference state initialisation. MUST be False for evaluation.

    Default False because, as implemented, it MEASURABLY HURTS. With it on,
    training was flat from iteration 360 to 1200 -- `error_hand_q` 0.35-0.38 and
    mean reward 4.7-5.0, never moving. 0.357 rad is what a ZERO-ACTION policy
    reaches by simply letting go, so 1200 iterations bought nothing. The same
    configuration from frame 0 reached 0.088 rad by iteration 840.

    The reason to expect it to help still stands: scored under this env's own
    reward the open-loop replay totals 19.255 against a trained policy's 13.037,
    ahead on every term, so the reward already prefers the demonstration and
    what fails is finding it. The defect is likely in this implementation rather
    than the idea -- the reset writes the reference pose with ZERO VELOCITY,
    while at frame 30 the reference has the object rising at ~0.3 m/s and the
    wrist already in motion. Every RSI episode therefore begins on a velocity
    discontinuity and has to re-establish the grasp from rest. Initialising
    velocities from the reference is the untested next step."""

    random_start_max_frac: float = 0.9
    """Latest start, as a fraction of the episode. Leaves something to do."""

    open_hand_reset_probability: float = 0.0
    """Fraction of lift-capable HOI resets that start at frame zero with an open hand."""

    open_hand_reset_pause_steps: int = 0
    """Control steps to hold the wrist at frame zero while the open hand forms a grasp."""

    object_pos_noise: float = 0.0
    """m, uniform per horizontal axis, applied at reset (v0.5 P4).

    Measured zero-shot sensitivity of the P3 policy, which saw none of this:
    nominal 18/18 at 98% mean lift; +-1 cm 15/18 at 93%; +-2 cm 13/18 at 86%.
    Object position is the weakest axis -- yaw +-15 deg costs 2 points and mass
    x1.5 costs 1 -- which follows from the object having always been exactly
    where the reference put it during training."""

    object_pos_noise_probability: float = 1.0
    """Fraction of resets perturbed; remaining resets retain the reference position."""

    object_yaw_noise: float = 0.0
    """rad, uniform, applied at reset."""

    object_noise_curriculum_start_steps: int = 0
    object_noise_curriculum_ramp_steps: int = 0
    object_noise_curriculum_offset_steps: int = 0

    wrist_lag_steps: int = 0
    """Control steps the wrist trails its target by (v0.5 P5).

    An arm controller does not reach its setpoint instantly. One step is 33 ms at
    this env's 30 Hz, so 1-3 steps spans the lag of a reasonably and a poorly
    tuned arm."""

    original_clock_grid: bool = False
    """Use regular control-time samples, with endpoint clamped for the final tick."""

    hold_steps: int = 0
    hold_steps_max: int = 0
    """Extra control steps to hold the reference's LAST frame before terminating.

    0 reproduces every measurement taken before 2026-10-04. It exists because
    the lift is still rising when the episode ends -- in 55 of 55 references,
    under every wrist condition, the policy's peak lift falls in the last three
    control steps, and those three steps carry about 9% of the reference's peak.
    So "mean lift fraction" has been measuring a truncated rise, and a wrist lag
    costs success partly by shifting that rise past the episode boundary rather
    than by losing the object: the seven references a 100 ms lag broke sat at
    0.89 of the reference peak (0.81-0.96) at nominal and 0.77 (0.72-0.80) under
    lag, a 0.117 drop of which roughly 0.09 is the three steps.

    An earlier version of this note bounded the loss at 5%, computed from the
    REFERENCE's object trajectory. That was the wrong curve: the policy rises
    later and steeper than the reference, and on its own curve the figure is 9%
    -- enough to push a marginal reference under the 0.80 gate, which 5% was
    not."""

    wrist_lag_max: int = 0
    """Upper end of a per-env lag range sampled at reset; 0 disables sampling.

    Measured zero-shot on a policy that saw a perfect wrist (gen-1 rollout @800):

        wrist             >=80%    mean lift   tracking
        perfect           51/58       86%       0.104
        lag 1 (33 ms)     48/58       81%       0.104
        lag 3 (100 ms)    33/58       72%       0.107

    Tracking does not move at all while the task halves, because the policy does
    NOT compensate -- it puts the fingers at the reference pose regardless of
    where the wrist actually is, so the error lands entirely on the task. The
    actor already sees `wrist_ctx` and `object_pose_in_wrist`, so the information
    is there; nothing in the reward asks it to be used."""

    wrist_noise: float = 0.0
    """m, Gaussian, added to the wrist position target each step."""

    wrist_noise_angular_scale: float = 2.0
    """`wrist_noise` is in metres; the rotational joints take radians. 2.0 makes
    1 cm of translation noise correspond to about 1.1 degrees of rotation."""
