"""Deployable tactile-history actor and privileged full-reference critic."""

import torch
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from dexfly_interface.hoi.benchmark.tactile_observation import (
    aggregate_contact_vectors,
    tactile_proprio_frame,
)
from dexfly_interface.hoi.data.reference_patterns import masked_reference

from .pattern_teacher import PatternCriticObservations, configure_pattern_teacher, references

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SENSORS = tuple("actor_tactile_" + finger for finger in FINGERS)


def measured_fingertip_force(env):
    """Normal + friction forces from ALL collision partners, in world frame."""
    forces = []
    normal_parts = []
    friction_parts = []
    for name in SENSORS:
        sensor = env.scene[name]
        normal = sensor.data.net_forces_w[:, 0, :]
        if not hasattr(env, "_actor_tactile_contact_views"):
            env._actor_tactile_contact_views = {}
        if name not in env._actor_tactile_contact_views:
            import isaaclab.sim as sim_utils
            from pxr import Usd, UsdPhysics

            stage = sim_utils.get_current_stage()
            robot_links = env.scene["robot"].root_physx_view.link_paths
            # Body paths with no collider cannot be a contact partner.
            keep = [
                i
                for i, path in enumerate(robot_links[0])
                if any(
                    prim.HasAPI(UsdPhysics.CollisionAPI)
                    for prim in Usd.PrimRange(stage.GetPrimAtPath(path))
                )
            ]
            dynamic = [
                asset.root_physx_view.prim_paths for asset in env.scene.rigid_objects.values()
            ]
            plate_cfg = getattr(env.cfg.scene, "plate", None)
            plate_prim = (
                stage.GetPrimAtPath(plate_cfg.prim_path)
                if plate_cfg is not None and "plate" not in env.scene.rigid_objects
                else Usd.Prim()
            )
            static_paths = (
                [
                    str(prim.GetPath())
                    for prim in Usd.PrimRange(plate_prim)
                    if prim.HasAPI(UsdPhysics.CollisionAPI)
                ]
                if plate_prim.IsValid()
                else []
            )
            filters = [
                [row[i] for i in keep] + [paths[index] for paths in dynamic] + static_paths
                for index, row in enumerate(robot_links)
            ]
            env._actor_tactile_contact_views[name] = (
                sensor._physics_sim_view.create_rigid_contact_view(
                    sensor.body_physx_view.prim_paths,
                    filter_patterns=filters,
                    max_contact_data_count=256 * env.num_envs,
                )
            )
        view = env._actor_tactile_contact_views[name]
        vectors, _, counts, starts = view.get_friction_data(env.physics_dt)
        friction = (
            aggregate_contact_vectors(vectors, counts, starts).reshape(env.num_envs, -1, 3).sum(1)
        )
        forces.append(normal + friction)
        normal_parts.append(normal)
        friction_parts.append(friction)
    result = torch.stack(forces, dim=1)
    env._actor_tactile_normal_world_N = torch.stack(normal_parts, dim=1)
    env._actor_tactile_friction_world_N = torch.stack(friction_parts, dim=1)
    return result


def reset_tactile_validity(env, env_ids):
    if not hasattr(env, "_tactile_invalid_until_step"):
        env._tactile_invalid_until_step = torch.zeros(
            env.num_envs, device=env.device, dtype=torch.long
        )
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    env._tactile_invalid_until_step[ids] = env.common_step_counter + 1


def tactile_actor_state(env):
    if not hasattr(env, "_tactile_invalid_until_step"):
        reset_tactile_validity(env, None)
    cmd = env.command_manager.get_term("reference")
    robot = cmd.robot
    if not hasattr(env, "_actor_tactile_body_ids"):
        env._actor_tactile_body_ids = robot.find_bodies(
            ["right_" + finger + "_elastomer" for finger in FINGERS], preserve_order=True
        )[0]
    if not hasattr(env, "_actor_tactile_palm_id"):
        env._actor_tactile_palm_id = robot.find_bodies("right_hand_C_MC")[0][0]
    q = robot.data.joint_pos[:, cmd.hand_ids]
    dq = robot.data.joint_vel[:, cmd.hand_ids]
    wrist = torch.cat(
        (robot.data.joint_pos[:, cmd.wrist_ids], robot.data.joint_vel[:, cmd.wrist_ids]), -1
    )
    force = measured_fingertip_force(env)
    valid = (env.common_step_counter >= env._tactile_invalid_until_step)[:, None].expand(-1, 5)
    # Cache one noisy measurement per control step, including the reset epoch.
    key = (env.common_step_counter, int(env._tactile_invalid_until_step.max()))
    if getattr(env.cfg, "teacher_observation_dr", False):
        if getattr(env, "_sensor_dr_key", None) != key:
            env._sensor_dr_key = key
            env._sensor_dr = (
                torch.randn_like(q) * 0.01,
                torch.randn_like(dq) * 0.02,
                torch.randn_like(wrist)
                * torch.tensor([0.002] * 3 + [0.017] * 3 + [0.01] * 6, device=env.device),
                1.0 + torch.randn_like(force) * getattr(env.cfg, "teacher_force_noise_std", 0.1),
                torch.rand_like(valid.float()) >= 0.02,
            )
        nq, ndq, nw, gain, keep = env._sensor_dr
        q = q + nq
        dq = dq + ndq
        wrist = wrist + nw
        force = force * gain
        valid = valid & keep
    return tactile_proprio_frame(
        q,
        dq,
        env.action_manager.action[:, :22],
        wrist,
        force,
        robot.data.body_quat_w[:, env._actor_tactile_body_ids],
        valid=valid,
        scale_N=env.cfg.tactile_force_scale_N,
        clip_N=env.cfg.tactile_force_clip_N,
        palm_quat_wxyz=robot.data.body_quat_w[:, env._actor_tactile_palm_id],
    )


def tactile_actor_command(env):
    cmd, q, tips = references(env)
    reference = masked_reference(q, tips, env.reference_joint_mask, env.reference_tip_mask)
    # Public task targets, never the true current object pose/velocity.
    goals = torch.cat(
        (
            cmd.object_reference_pos * cmd.object_present[:, None],
            cmd.object_reference_quat * cmd.object_present[:, None],
            cmd.object_present.float()[:, None],
            cmd.wrist_reference,
        ),
        -1,
    )
    return torch.cat((reference, goals), -1)


@configclass
class TactileActorObservations(ObservationGroupCfg):
    state_history = ObservationTermCfg(
        func=tactile_actor_state, history_length=8, flatten_history_dim=True
    )
    command = ObservationTermCfg(func=tactile_actor_command)

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False


@configclass
class TactilePatternObservations:
    policy = TactileActorObservations()
    critic = PatternCriticObservations()


def configure_tactile_pattern_teacher(
    cfg,
    patterns,
    history_length=8,
    force_scale_N=10.0,
    force_clip_N=40.0,
    *,
    reward_reference_scope="full",
    tracking_tip_std=0.04,
):
    if history_length < 1:
        raise ValueError("History length must be positive")
    configure_pattern_teacher(
        cfg,
        patterns,
        reward_reference_scope=reward_reference_scope,
        tracking_tip_std=tracking_tip_std,
    )
    cfg.events.tactile_validity = EventTermCfg(func=reset_tactile_validity, mode="reset")
    cfg.observations = TactilePatternObservations()
    cfg.observations.policy.state_history.history_length = history_length
    cfg.tactile_force_scale_N = force_scale_N
    cfg.tactile_force_clip_N = force_clip_N
    for finger, name in zip(FINGERS, SENSORS, strict=False):
        setattr(
            cfg.scene,
            name,
            ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Robot/right_" + finger + "_elastomer",
                filter_prim_paths_expr=[],
                max_contact_data_count_per_prim=256,
                history_length=0,
            ),
        )
    return 113 * history_length + 78
