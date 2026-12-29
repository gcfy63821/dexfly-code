"""Original deployed student's frame-zero open reset, with no actor command."""

import json
from pathlib import Path

import torch

from dexfly_interface.pregrasp import choose


class ResetRuntime:
    def __init__(self, env, wrapped, rows, settings, seed, perturb, output, approach_lift_m=0.0):
        self.env, self.wrapped, self.rows = env, wrapped, rows
        self.cmd = env.command_manager.get_term("reference")
        self.output = Path(output)
        self.episode = 0
        self.seed = seed
        self.approach_lift_m = approach_lift_m
        if approach_lift_m:
            if not all(r["rollout_mode"] == "precontact" for r in rows):
                raise ValueError("Approach clearance only tested with precontact mode")
            from .approach import install_approach_clearance

            install_approach_clearance(
                self.cmd,
                torch.tensor([r["switch_frame"] for r in rows], device=env.device),
                approach_lift_m,
            )
        library_path = Path(__file__).resolve().parents[1] / "dexfly_interface/pregrasps.json"
        library = json.loads(library_path.read_text())
        order = [library["joint_names"].index(n) for n in settings["joint_names"]]
        self.names = [p["name"] for p in library["poses"]]
        self.joint_names = settings["joint_names"]
        self.poses = torch.tensor(
            [[p["q"][i] for i in order] for p in library["poses"]], device=env.device
        )
        bounds = env.v1_real_hand_bounds
        clipped = self.poses.clamp(bounds[:, 0], bounds[:, 1])
        error = float((self.poses - clipped).abs().max())
        raw_poses = self.poses.clone()
        self.poses = clipped
        (self.output / "pregrasp_alignment.json").write_text(
            json.dumps(
                dict(
                    joint_names=settings["joint_names"],
                    source_indices=order,
                    max_limit_projection_rad=error,
                    raw_poses=raw_poses.cpu().tolist(),
                    limit_adjustment_rad=(clipped - raw_poses).cpu().tolist(),
                    poses=self.poses.cpu().tolist(),
                    names=self.names,
                ),
                indent=2,
            )
        )
        actual = [json.loads(Path(p).read_text())["key"] for p in self.cmd.cfg.sequences]
        assert actual == [json.loads(Path(r["reference"]).read_text())["key"] for r in rows]

    def reset(self):
        env, cmd = self.env, self.cmd
        cmd.clock_paused = False
        self.wrapped.reset()
        if self.approach_lift_m:
            wrist = cmd.robot.data.joint_pos[:, cmd.wrist_ids].clone()
            wrist[:, 2] += self.approach_lift_m
            cmd.robot.write_joint_state_to_sim(
                wrist, torch.zeros_like(wrist), joint_ids=cmd.wrist_ids
            )
            cmd.robot.set_joint_position_target(wrist, joint_ids=cmd.wrist_ids)
        poses, events = choose(
            self.rows,
            self.joint_names,
            env.v1_real_hand_bounds.cpu().numpy(),
            self.poses.cpu().numpy(),
            self.seed + self.episode,
        )
        self.open_q = torch.tensor(poses, device=env.device, dtype=torch.float32)
        hand = env.action_manager.get_term("hand")
        lower = torch.maximum(env.v1_real_hand_bounds[:, 0], hand._offset - hand._scale)
        upper = torch.minimum(env.v1_real_hand_bounds[:, 1], hand._offset + hand._scale)
        projected = self.open_q.clamp(lower, upper)
        adjustment = (projected - self.open_q).abs().amax(-1).cpu().tolist()
        self.open_q = projected
        assert cmd.env_episode.tolist() == list(range(len(self.rows)))
        assert not cmd.time_step.any()
        cmd.robot.write_joint_state_to_sim(
            self.open_q, torch.zeros_like(self.open_q), joint_ids=cmd.hand_ids
        )
        env.action_manager.reset()
        env.sim.forward()
        env.scene.update(env.physics_dt)
        env.v1_pattern_ids.fill_(0)
        env.v1_object_goal_valid = cmd.object_present.clone()
        env.v1_reset_generation += 1
        env.observation_manager.reset()
        groups = self.wrapped.get_observations()
        cmd.clock_paused = True
        with (self.output / "resets.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        episode=self.episode,
                        frame=0,
                        pregrasp_events=events,
                        action_range_adjustment_rad=adjustment,
                        pregrasp_names=self.names,
                        handoff_q=cmd.robot.data.joint_pos[:, cmd.hand_ids].cpu().tolist(),
                        common_step_counter=env.common_step_counter,
                        wrist_offset=cmd.wrist_offset.cpu().tolist(),
                    )
                )
                + "\n"
            )
        self.episode += 1
        return groups, cmd.valid_steps[cmd.env_episode] - 1
