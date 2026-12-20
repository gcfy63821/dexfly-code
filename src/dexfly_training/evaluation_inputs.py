"""Use training's scripted prefix and checkpoint-specific fixed q context."""


def schedule(rows):
    modes = {row["rollout_mode"] for row in rows}
    if len(modes) != 1:
        raise ValueError("Reference pause mode must be homogeneous within a scene")
    mode = next(iter(modes))
    if mode == "legacy":
        return 30, [30] * len(rows)
    if mode == "precontact":
        switches = [row["switch_frame"] for row in rows]
        if any(t is None or t <= 0 for t in switches):
            raise ValueError("Precontact mode requires positive T-5")
        return 0, switches
    raise ValueError(mode)


def context_q(mode, reset_q, rows):
    if mode in ("initial_q", "handoff_q", "none"):
        return reset_q.clone()
    if mode == "desired_q":
        return reset_q.new_tensor([row["desired_q"] for row in rows])
    raise ValueError(f"Unknown context mode: {mode}")


def restore_reference_grasp(env, wrapped, cmd, robot, reset):
    """Evaluation-only: restore actual reference frame0 q after open reset."""
    import torch

    # ref_hand is already in the runtime hand joint order, unlike raw NPZ arrays.
    q = cmd.ref_hand[cmd.env_episode, 0].clone()
    if q.shape != (len(reset.rows), len(cmd.hand_ids)):
        raise ValueError("Reference hand shape mismatch")
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=cmd.hand_ids)
    robot.set_joint_position_target(q, joint_ids=cmd.hand_ids)
    reset.open_q = q.clone()
    env.sim.forward()
    env.scene.update(env.physics_dt)
    env.observation_manager.reset()
    return wrapped.get_observations()
