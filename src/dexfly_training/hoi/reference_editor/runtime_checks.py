"""Pre-PPO checks against the instantiated restored-recipe environment."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch

from ..control.checkpoint_joint_order import read_joint_order
from ..control.tracking_reference import pack_reference, reference_batch


def run_checks(env, runner, output):
    from ..control import environment as rewards

    editor = env.button_training_editor
    cmd = editor.cmd
    output = Path(output)
    report = {"status": "running", "num_envs": env.num_envs, "allocation": editor.allocation_counts}
    fields = ("mode", "delay", "hold", "elapsed")
    saved = {name: getattr(editor, name).clone() for name in fields}
    saved_time = cmd.time_step.clone()
    saved_packet = editor.cached_packet
    zero = torch.zeros(1, dtype=torch.long, device=env.device)

    def eq(a, b, name):
        if not torch.equal(a, b):
            raise RuntimeError(f"{name}: maximum difference {float((a - b).abs().max())}")

    def expected(index):
        episode = cmd.env_episode
        return (
            cmd.ref_hand[episode, index],
            cmd.spatial_wrist(cmd.ref_wrist[episode, index]),
            cmd.spatial_position(cmd.ref_object_pos[episode, index]),
            cmd.spatial_orientation(cmd.ref_object_quat[episode, index]),
        )

    try:
        # Check actual configured functions before any numeric reward tests.
        # The manager is the authoritative list used during stepping.
        terms = {
            name: {
                "weight": env.reward_manager.get_term_cfg(name).weight,
                "function": env.reward_manager.get_term_cfg(name).func.__name__,
            }
            for name in env.reward_manager.active_terms
        }
        required = {
            "object_tracking": {"weight": 16, "function": "object_position_reward"},
            "object_orientation": {"weight": 12, "function": "object_orientation_reward"},
            "object_pose_fine": {"weight": 8.0, "function": "object_pose_fine_reward"},
            "final_object": {"weight": 1.0, "function": "final_object_reward"},
        }
        report["actual_reward_terms"] = terms
        if terms != required:
            raise RuntimeError(f"Reward configuration differs from restored group: {terms}")
        if set(env.termination_manager.active_terms) != {"time_out", "reference_done"}:
            raise RuntimeError("Button editing changed restored termination conditions")
        report["original_reward_functions_and_weights"] = True
        # The original branch must preserve all feature, mask and valid bits.
        editor.mode.zero_()
        editor.elapsed.copy_(cmd.time_step)
        editor.cached_packet = None
        native = pack_reference(
            *reference_batch(cmd, env.tracking_bank, env.cfg.tracking_frames, env.cfg.tracking_spacing_s)
        )
        eq(editor.packet(), native, "original 738-dimensional packet")
        report["original_packet_bitwise_equal"] = True
        # Exercise every current source frame; no future-slot equivalence is implied.
        editor.mode.fill_(2)
        editor.delay.zero_()
        max_frames = int(editor.length.max())
        for tick in range(max_frames):
            editor.elapsed.fill_(tick)
            index = torch.minimum(editor.elapsed, editor.length - 1)
            actual = editor.sample(zero)
            for name, result, target in zip(
                ("hand", "wrist", "object_position", "object_quaternion"),
                actual[:4],
                expected(index),
                strict=False,
            ):
                eq(result[:, 0], target, "zero-delay current " + name)
        report["zero_delay_current_targets"] = {
            "passed": True,
            "ticks_checked": max_frames,
            "all_envs": True,
        }
        editor.delay.fill_(editor.delay_max_steps)
        paused = expected(editor.pause)
        for tick in range(editor.delay_max_steps):
            editor.elapsed.copy_(editor.pause + tick)
            actual = editor.sample(zero)
            for name, result, target in zip(
                ("hand", "wrist", "object_position", "object_quaternion"),
                actual[:4],
                paused,
                strict=False,
            ):
                eq(result[:, 0], target, "paused " + name)
        report["coupled_pause_all_frames"] = True
        # Use actual reference geometry/configuration with ideal measured object pose.
        end = editor.length - 1

        class Scene(dict):
            env_origins = env.scene.env_origins

        proxy = NS(
            command_manager=env.command_manager,
            cfg=env.cfg,
            device=env.device,
            scene=Scene(
                object=NS(
                    data=NS(
                        root_pos_w=cmd.spatial_position(cmd.ref_object_pos[cmd.env_episode, end])
                        + env.scene.env_origins,
                        root_quat_w=cmd.spatial_orientation(
                            cmd.ref_object_quat[cmd.env_episode, end]
                        ),
                    )
                )
            ),
        )
        results = {}
        # A second fixture uses exactly representable ideal geometry. Arbitrary
        # fp32 quaternions can give acos(dot(q,q)) > 0 after normalization even
        # for equal inputs. Test the real geometry against its d=0 result
        # bitwise, and the exact ideal fixture against 32.4 without loosening it.
        zeros = torch.zeros_like(env.scene.env_origins)
        identity = torch.zeros((env.num_envs, 4), device=env.device)
        identity[:, 0] = 1
        ideal_cmd = NS(
            env_episode=torch.arange(env.num_envs, device=env.device),
            valid_steps=editor.length,
            time_step=cmd.time_step,
            ref_object_pos=torch.zeros((env.num_envs, max_frames, 3), device=env.device),
            ref_object_quat=identity[:, None].expand(-1, max_frames, -1),
            spatial_position=lambda value: value,
            spatial_orientation=lambda value: value,
            spatial_pivot=zeros,
            spatial_translation=zeros,
            spatial_yaw=torch.zeros(env.num_envs, device=env.device),
            object_present=cmd.object_present,
        )

        class IdealScene(dict):
            env_origins = zeros

        ideal_env = NS(
            command_manager=NS(get_term=lambda _: ideal_cmd),
            cfg=env.cfg,
            device=env.device,
            scene=IdealScene(object=NS(data=NS(root_pos_w=zeros, root_quat_w=identity))),
        )
        no_delay = None
        for delay in sorted({0, 10, 30, 60, editor.delay_max_steps}):
            editor.delay.fill_(delay)
            editor.hold.fill_(editor.fixed_hold)
            editor.elapsed.copy_(editor.done_at())
            cmd.time_step.copy_(editor._indices(zero)[0][:, 0])
            value = rewards.final_object_reward(proxy)[cmd.object_present]
            if no_delay is None:
                no_delay = value.clone()
            eq(value, no_delay, "real geometry terminal reward versus zero delay")
            ideal = rewards.final_object_reward(ideal_env)[cmd.object_present]
            torch.testing.assert_close(ideal, torch.full_like(ideal, 32.4), rtol=0, atol=1e-3)
            results[str(delay)] = {
                "ideal_min": float(ideal.min()),
                "ideal_max": float(ideal.max()),
                "real_geometry_min": float(value.min()),
                "real_geometry_max": float(value.max()),
                "real_geometry_equals_zero_delay": True,
            }
        report["ideal_terminal_reward"] = results
        report["reward_geometry_scope"] = (
            "Real source/augmentation/config and production reward; ideal measured object pose injected."
        )
        # Compare all four original reward terms for the same static geometry.
        # Inject geometry only; execute the instantiated recipe's production formulas.
        identity_pose = torch.zeros((env.num_envs, 7), device=env.device)
        identity_pose[:, 6] = 1
        goal = {"object_target": identity_pose, "object_valid": cmd.object_present}
        old_goal, old_state = rewards._reward_goal, rewards._object_state
        try:
            rewards._reward_goal = lambda _: goal
            rewards._object_state = lambda _: (identity_pose, None)
            editor.mode.zero_()
            cmd.time_step.copy_(editor.pause)
            position = rewards.object_position_reward(env)
            orientation = rewards.object_orientation_reward(env)
            fine = rewards.object_pose_fine_reward(env)
            nominal_static = (
                16 * position + 12 * orientation + 8 * fine + rewards.final_object_reward(proxy)
            )
            editor.mode.fill_(1)
            editor.elapsed.copy_(editor.pause + editor.delay_max_steps)
            cmd.time_step.copy_(editor._indices(zero)[0][:, 0])
            waiting_static = (
                16 * rewards.object_position_reward(env)
                + 12 * rewards.object_orientation_reward(env)
                + 8 * rewards.object_pose_fine_reward(env)
                + rewards.final_object_reward(proxy)
            )
            if not torch.all(waiting_static >= nominal_static - 1e-6):
                raise RuntimeError("Static waiting geometry receives lower original reward")
            report["static_wait_all_original_rewards"] = {
                "passed": True,
                "min_wait_minus_nominal": float((waiting_static - nominal_static).min()),
                "scope": "Identical injected static geometry, same source frame, all four production rewards",
            }
        finally:
            rewards._reward_goal, rewards._object_state = old_goal, old_state
        if env.cfg.is_finite_horizon or not env.cfg.terminations.reference_done.time_out:
            raise RuntimeError("Reference exhaustion must be timeout with value bootstrap")
        editor.mode.fill_(2)
        editor.delay.fill_(editor.delay_max_steps)
        editor.hold.fill_(editor.fixed_hold)
        longest = int(editor.done_at()[editor.edited_slots].max())
        if longest >= env.max_episode_length:
            raise RuntimeError(
                f"Edited horizon {longest} reaches global limit {env.max_episode_length}"
            )
        report["horizon"] = {
            "maximum_edited_last_frame": longest,
            "global_steps": env.max_episode_length,
            "reference_done_is_timeout": True,
            "finite_horizon": False,
        }
        if not runner.cfg.get("checkpoint_joint_order_sidecar"):
            raise RuntimeError("Per-checkpoint joint-order sidecars are not enabled")
        order = read_joint_order(output / "preflight.pt")
        actual_names = [cmd.robot.joint_names[i] for i in cmd.hand_ids]
        if order["joint_names"] != actual_names:
            raise RuntimeError("Saved action joint order differs from instantiated robot")
        report["joint_order"] = order["joint_names"]
        for name in (
            "released",
            "support_steps",
            "release_age",
            "waiting_started",
            "release_timed_out",
        ):
            if getattr(editor, name).any():
                raise RuntimeError(f"Reset left nonzero {name}")
        report["reset_initial_state_clear"] = True
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=repr(exc))
        raise
    finally:
        for name, value in saved.items():
            getattr(editor, name).copy_(value)
        cmd.time_step.copy_(saved_time)
        editor.cached_packet = saved_packet
        (output / "button_runtime_checks.json").write_text(json.dumps(report, indent=2) + "\n")
        print("[ButtonRuntimeChecks]", json.dumps(report), flush=True)
    return report
