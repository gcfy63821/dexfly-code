"""Asymmetric PPO environment with episode-stable semantic command patterns."""

import torch
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg
from isaaclab.utils import configclass

from dexfly_interface.hoi.data.reference_patterns import (
    PATTERNS,
    hand_tracking_reward,
    masked_reference,
    pattern_masks,
)

from .contact_teacher import object_context


def reset_patterns(env, env_ids, pattern_names=PATTERNS):
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    allowed = torch.tensor([PATTERNS.index(name) for name in pattern_names], device=env.device)
    if not hasattr(env, "reference_pattern_ids"):
        env.reference_pattern_ids = allowed[
            torch.arange(env.num_envs, device=env.device) % len(allowed)
        ]
    else:
        env.reference_pattern_ids[ids] = allowed[
            torch.randint(len(allowed), (len(ids),), device=env.device)
        ]
    env.reference_joint_mask, env.reference_tip_mask = pattern_masks(env.reference_pattern_ids)


def references(env):
    from dexfly_interface.hoi.benchmark.hand_fk import HandFK

    if not hasattr(env, "reference_pattern_ids"):
        reset_patterns(env, None)
    if not hasattr(env, "_pattern_fk"):
        env._pattern_fk = HandFK(env.device)
    cmd = env.command_manager.get_term("reference")
    q = cmd.hand_reference
    return cmd, q, env._pattern_fk(q)


def pattern_observation(env, privileged=False):
    cmd, q, tips = references(env)
    state = torch.cat(
        (
            cmd.robot.data.joint_pos[:, cmd.hand_ids],
            cmd.robot.data.joint_vel[:, cmd.hand_ids],
            env.action_manager.action,
            object_context(env),
        ),
        dim=-1,
    )
    if privileged:
        ref = torch.cat(
            (q, tips.flatten(1), env.reference_joint_mask.float(), env.reference_tip_mask.float()),
            dim=-1,
        )
    else:
        ref = masked_reference(q, tips, env.reference_joint_mask, env.reference_tip_mask)
    # Object motion is an explicit task requirement in this first environment.
    # Target is actor-visible; no hidden object reward goal.
    goals = torch.cat(
        (
            cmd.object_reference_pos * cmd.object_present[:, None],
            cmd.object_reference_quat * cmd.object_present[:, None],
            cmd.object_present.float()[:, None],
            cmd.wrist_reference,
        ),
        dim=-1,
    )
    return torch.cat((state, ref, goals), dim=-1)


def pattern_hand_tracking(env, reference_scope="full", joint_std=0.3, tip_std=0.04):
    from isaaclab.utils.math import quat_apply_inverse

    from dexfly_interface.hoi.robots.constants import fingertip_body_names

    cmd, q, tips = references(env)
    if not hasattr(env, "_pattern_tip_ids"):
        env._pattern_tip_ids = cmd.robot.find_bodies(fingertip_body_names(), preserve_order=True)[0]
        env._pattern_palm_id = cmd.robot.find_bodies("right_hand_C_MC")[0][0]
    palm = env._pattern_palm_id
    robot = cmd.robot
    delta = robot.data.body_pos_w[:, env._pattern_tip_ids] - robot.data.body_pos_w[:, palm, None]
    orientation = robot.data.body_quat_w[:, palm, None].expand(-1, 5, -1)
    actual = quat_apply_inverse(orientation.reshape(-1, 4), delta.reshape(-1, 3)).reshape(-1, 5, 3)
    return hand_tracking_reward(
        robot.data.joint_pos[:, cmd.hand_ids],
        q,
        actual,
        tips,
        env.reference_joint_mask,
        env.reference_tip_mask,
        reference_scope=reference_scope,
        joint_std=joint_std,
        tip_std=tip_std,
    )


@configclass
class PatternActorObservations(ObservationGroupCfg):
    command = ObservationTermCfg(func=pattern_observation)

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False


@configclass
class PatternCriticObservations(ObservationGroupCfg):
    command = ObservationTermCfg(func=pattern_observation, params={"privileged": True})

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False


@configclass
class PatternObservations:
    policy = PatternActorObservations()
    critic = PatternCriticObservations()


def configure_pattern_teacher(
    cfg, patterns=PATTERNS, *, reward_reference_scope="full", tracking_tip_std=0.04
):
    cfg.observations = PatternObservations()
    cfg.events.reference_patterns = EventTermCfg(
        func=reset_patterns, mode="reset", params={"pattern_names": tuple(patterns)}
    )
    cfg.rewards.hand_tracking = RewardTermCfg(
        func=pattern_hand_tracking,
        weight=1.0,
        params={
            "reference_scope": reward_reference_scope,
            "joint_std": 0.3,
            "tip_std": tracking_tip_std,
        },
    )
