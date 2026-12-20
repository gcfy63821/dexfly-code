"""Isaac Lab reward terms for the button-conditioned SONIC teacher."""

import torch

from .training_clock import ALWAYS_ZERO, DELAYED_HOLD, RETURN_RELEASE
from .training_rewards import (
    capped_finger_contact,
    forbidden_contact,
    full_hand_overforce,
    joint_pose_score,
    object_link_forces,
    raw_action_excess,
)


def _state(env):
    from ..system0_v1.release_reward_adapter import initialize

    initialize(env)
    editor = env.button_training_editor
    cmd = editor.cmd
    return_start = editor.length - 1 + editor.delay + editor.hold
    still_returning = (
        (editor.mode == RETURN_RELEASE) & ~editor.released & (editor.elapsed >= return_start)
    )
    source_index = torch.where(still_returning, editor.length - 1, editor.current_source_index)
    distance = env._release_reference_distance[cmd.env_episode, source_index]
    button_zero = (editor.mode == ALWAYS_ZERO) | (
        ((editor.mode == DELAYED_HOLD) | (editor.mode == RETURN_RELEASE))
        & (editor.elapsed < editor.pause + editor.delay)
    )
    forbidden = button_zero | editor.released | (~cmd.object_present.bool())
    no_expected_contact = (distance >= 0.015).all(dim=-1) | forbidden
    return editor, cmd, distance, forbidden, no_expected_contact


def stage_hand_tracking(env):
    from ..system0_v1.release_reward_adapter import hand_reward

    editor, cmd, _, _, no_contact = _state(env)
    q = cmd.robot.data.joint_pos[:, cmd.hand_ids]
    link_score = hand_reward(env)
    joint_score = joint_pose_score(q, editor.hand)
    weight = torch.where(no_contact, 8.0, 1.0)
    return weight * (link_score + joint_score)


def capped_contact_reward(env):
    editor, cmd, distance, forbidden, _ = _state(env)
    fingers = ("thumb", "index", "middle", "ring", "pinky")
    force = torch.stack(
        [
            env.scene["grasp_" + finger + "_elastomer"].data.force_matrix_w[:, 0, 0, :]
            for finger in fingers
        ],
        dim=1,
    )
    return capped_finger_contact(force, distance) * cmd.object_present * ~forbidden


def full_hand_force_penalty(env):
    _, cmd, _, _, _ = _state(env)
    return full_hand_overforce(object_link_forces(env)) * cmd.object_present


def forbidden_contact_penalty(env):
    _, cmd, _, forbidden, _ = _state(env)
    return forbidden_contact(object_link_forces(env), forbidden & cmd.object_present)


def action_excess_penalty(env):
    return raw_action_excess(env.action_manager.get_term("hand")._raw_actions)


def button_final_object_reward(env):
    """Keep the existing 30/5/1 terminal formula on the edited goal clock."""
    from ..system0_v1.geometry import rotation_error
    from ..system0_v1.spatial_augmentation import transform_position

    editor, cmd, _, _, _ = _state(env)
    end = editor.length - 1
    terminal = torch.where(
        (editor.mode == ALWAYS_ZERO) | (editor.mode == RETURN_RELEASE), editor.pause, end
    )
    episode = cmd.env_episode
    obj = env.scene["object"].data
    pos = cmd.spatial_position(cmd.ref_object_pos[episode, terminal]) + env.scene.env_origins
    quat = cmd.spatial_orientation(cmd.ref_object_quat[episode, terminal])
    distance = (obj.root_pos_w - pos).norm(dim=-1)
    angle = rotation_error(obj.root_quat_w[:, [1, 2, 3, 0]], quat[:, [1, 2, 3, 0]])
    window = env.cfg.v1_final_reward_window
    indices = (terminal[:, None] - torch.arange(window, device=env.device)).clamp_min(0)
    trailing = (
        transform_position(
            cmd.ref_object_pos[episode[:, None], indices],
            cmd.spatial_pivot[:, None],
            cmd.spatial_translation[:, None],
            cmd.spatial_yaw[:, None],
        )
        + env.scene.env_origins[:, None]
    )
    approach = (obj.root_pos_w[:, None] - trailing).norm(dim=-1).amin(-1)
    # Only edited forward trajectories consume the sampled delay. ORIGINAL
    # episodes end on the unmodified clock even when reset sampled a delay.
    delayed = (editor.mode == DELAYED_HOLD) | (editor.mode == RETURN_RELEASE)
    forward_time = torch.where(delayed, editor.elapsed - editor.delay, editor.elapsed)
    ramp = ((forward_time.float() - (terminal - window + 1)) / window).clamp(0, 1)
    ramp = torch.where(
        editor.mode == RETURN_RELEASE, (editor.release_age.float() / 15).clamp(0, 1), ramp
    )
    return (
        (30 * torch.exp(-15 * distance) + 5 * torch.exp(-3 * angle) + torch.exp(-15 * approach))
        * ramp
        * cmd.object_present
    )


def _drop_state(env):
    editor, cmd, _, _, _ = _state(env)
    if not hasattr(env, "_button_ever_lifted"):
        env._button_ever_lifted = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    object_z = env.scene["object"].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    table_z = cmd.ref_object_pos[cmd.env_episode, 0, 2]
    env._button_ever_lifted |= cmd.object_present & (object_z > table_z + 0.02)
    from .contacts import read_support_contact

    supported = read_support_contact(env)
    dropped = env._button_ever_lifted & (object_z < table_z + 0.01) & ~supported
    dropped &= cmd.object_present & (editor.mode != ALWAYS_ZERO)
    return dropped


def drop_penalty(env):
    return _drop_state(env).float()


def drop_done(env):
    return _drop_state(env)


def reset_drop_state(env, env_ids):
    if not hasattr(env, "_button_ever_lifted"):
        env._button_ever_lifted = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    ids = slice(None) if env_ids is None else env_ids
    env._button_ever_lifted[ids] = False


def pregrasp_tracking(env):
    """Only supervise the edited waiting/released hand; original tasks stay intact."""
    editor = env.button_training_editor
    cmd = editor.cmd
    waiting = (editor.mode == ALWAYS_ZERO) | (
        ((editor.mode == DELAYED_HOLD) | (editor.mode == RETURN_RELEASE))
        & (editor.elapsed < editor.pause + editor.delay)
    )
    active = ((waiting & (editor.elapsed >= editor.pause)) | editor.released) & (editor.close > 0)
    target = cmd.ref_hand[cmd.env_episode, editor.pause]
    q = cmd.robot.data.joint_pos[:, cmd.hand_ids]
    return joint_pose_score(q, target) * active


def configure(cfg, settings):
    from isaaclab.managers import EventTermCfg, RewardTermCfg, TerminationTermCfg

    if settings.get("button_reward_profile") == "pregrasp_only":
        cfg.rewards.button_pregrasp = RewardTermCfg(
            func=pregrasp_tracking, weight=float(settings.get("button_pregrasp_weight", 1.0))
        )
        # Same terminal formula and coefficient, evaluated on the edited clock.
        cfg.rewards.final_object.func = button_final_object_reward
        return
    # Keep the five existing object terms unchanged; replace only the requested
    # hand/contact/safety terms after Release has configured the base recipe.
    cfg.rewards.hand_tracking = RewardTermCfg(func=stage_hand_tracking, weight=1.0)
    cfg.rewards.release_finger_contact = RewardTermCfg(func=capped_contact_reward, weight=3.0)
    cfg.rewards.excessive_contact_force = RewardTermCfg(func=full_hand_force_penalty, weight=-1.0)
    cfg.rewards.forbidden_object_contact = RewardTermCfg(
        func=forbidden_contact_penalty, weight=-2.0
    )
    cfg.rewards.action_excess = RewardTermCfg(func=action_excess_penalty, weight=-0.1)
    cfg.rewards.drop = RewardTermCfg(func=drop_penalty, weight=-10.0)
    cfg.rewards.final_object = RewardTermCfg(func=button_final_object_reward, weight=1.0)
    cfg.terminations.button_drop = TerminationTermCfg(func=drop_done)
    cfg.events.button_drop_reset = EventTermCfg(func=reset_drop_state, mode="reset")
