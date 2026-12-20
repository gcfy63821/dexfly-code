"""Object/contact training for a shared teacher with an 88-D command prefix.

The teacher optionally reads 52 object/context fields. Interface students retain
their own observations and receive teacher actions only during training.
"""

from pathlib import Path

import torch
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, RewardTermCfg
from isaaclab.utils import configclass

from . import mdp
from .hand_local_env_cfg import GRASP_SENSORS


def joint_command_observation(env):
    cmd = env.command_manager.get_term("reference")
    limits = cmd.robot.data.soft_joint_pos_limits[0, cmd.hand_ids]
    target = (
        cmd.achieved_hand_goals[cmd.env_episode, cmd.time_step]
        if cmd.achieved_hand_goals is not None
        else (cmd.hand_reference if cmd.cfg.trajectory_reference_only else cmd.hand_command).clamp(
            limits[:, 0], limits[:, 1]
        )
    )
    return torch.cat(
        (
            cmd.robot.data.joint_pos[:, cmd.hand_ids],
            cmd.robot.data.joint_vel[:, cmd.hand_ids],
            env.action_manager.action,
            target,
        ),
        dim=-1,
    )


def cmd_object_present(env):
    cmd = env.command_manager.get_term("reference")
    return cmd.object_present.float().unsqueeze(-1)


def object_context(env):
    # 52 privileged teacher fields; the last field marks object presence.
    forces = mdp.contact_forces(env, GRASP_SENSORS)
    present = cmd_object_present(env)
    return torch.cat(
        (
            mdp.wrist_context(env, "reference"),
            mdp.object_pose_in_wrist(env, "reference") * present,
            env.scene["object"].data.root_vel_w.clamp(-20, 20) * present,
            torch.log1p(forces) / 3 * present,
            present,
        ),
        dim=-1,
    )


def critic_observation(env):
    return torch.cat((joint_command_observation(env), object_context(env)), dim=-1)


def contact_retention(env):
    cmd = env.command_manager.get_term("reference")
    required = cmd.contact_reference > 0.2
    live = mdp.contact_forces(env, GRASP_SENSORS) > 0.5
    # Recorded non-contact is not an instruction to forbid contact.
    recall = (live & required).sum(-1) / required.sum(-1).clamp(min=1)
    return recall * (cmd.phase_onehot[:, 0] < 0.5)


@configclass
class JointActorObservations(ObservationGroupCfg):
    command = ObservationTermCfg(func=joint_command_observation)

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False


@configclass
class ContactCriticObservations(ObservationGroupCfg):
    context = ObservationTermCfg(func=critic_observation)

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False


def measured_pad_net_contact_features(env):
    from dexfly_interface.hoi.benchmark.hand_contact_context import PAD_BODIES
    from dexfly_interface.hoi.benchmark.hand_self_contact import (
        self_pad_contact_features,
    )

    forces = torch.cat([env.scene["grasp_" + name].data.net_forces_w for name in PAD_BODIES], dim=1)
    return self_pad_contact_features(forces, PAD_BODIES)


def shared_constraint_teacher_observation(
    env,
    mixed_command_roles=False,
    role_block_size=1,
    geometry_checkpoint=None,
    self_pad_contact_features=False,
    contact_force_noise_std=0,
):
    from dexfly_interface.hoi.benchmark.hand_fk import HandFK
    from dexfly_interface.hoi.benchmark.hand_teacher_commands import (
        shared_teacher_observation,
    )

    if not hasattr(env, "_shared_constraint_fk"):
        env._shared_constraint_fk = HandFK(env.device)
    raw = critic_observation(env)
    result = shared_teacher_observation(raw, env._shared_constraint_fk(raw[:, 66:88]), True)
    if mixed_command_roles:
        if not hasattr(env, "teacher_geometry_prior"):
            from dexfly_interface.hoi.algorithms.dagger_ppo import _FrozenTeacher

            env.teacher_geometry_prior = _FrozenTeacher(geometry_checkpoint, env.device)
        tip = compiled_fingertip_teacher_observation(env, shared_commands=True)
        required = (torch.arange(env.num_envs, device=env.device) // role_block_size) % 2 == 0
        result = torch.where(required[:, None], result, tip)
    if contact_force_noise_std:
        from dexfly_interface.hoi.benchmark.hand_contact_context import (
            perturb_teacher_contact_forces,
        )

        result = perturb_teacher_contact_forces(result, contact_force_noise_std)
    if self_pad_contact_features:
        result = torch.cat((result, measured_pad_net_contact_features(env)), -1)
    return result


def mixed_contact_pose_tracking(env, command_name="reference", std=0.3, role_block_size=1):
    required = (torch.arange(env.num_envs, device=env.device) // role_block_size) % 2 == 0
    joint = physical_pose_tracking(env, command_name, std)
    tip = fingertip_pose_tracking(env, command_name, 0.01)
    return torch.where(required, joint, tip)


@configclass
class SharedConstraintTeacherObservations(ObservationGroupCfg):
    command = ObservationTermCfg(func=shared_constraint_teacher_observation)

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False


@configclass
class SharedContactObservations:
    policy = JointActorObservations()
    critic = ContactCriticObservations()
    teacher = JointActorObservations()


def configure_contact_teacher(
    cfg, contacts_file, robot_usd, action_metadata, actor_object_context=False, physical_reset=False
):
    from dexfly_interface.hoi.benchmark.assets import use_robot_usd

    use_robot_usd(cfg, robot_usd)
    from dexfly_interface.hoi.tasks.direct.hand_motion.env import prepared_cfg

    cfg.scene.robot.actuators = prepared_cfg(robot_usd).robot_cfg.actuators
    cfg.actions.hand.scale = dict(
        zip(action_metadata["joint_names"], action_metadata["action_scale"], strict=False)
    )
    cfg.actions.hand.offset = dict(
        zip(action_metadata["joint_names"], action_metadata["action_offset"], strict=False)
    )
    if physical_reset:
        configure_physical_reset(cfg)
    configure_source_ground(cfg)
    cfg.observations = SharedContactObservations()
    if actor_object_context:
        cfg.observations.policy = ContactCriticObservations()
    if action_metadata.get("policy_observation_width", 88) > 88:
        cfg.observations.teacher = ContactCriticObservations()
    if action_metadata.get("shared_teacher_commands") or action_metadata.get(
        "teacher_shared_commands"
    ):
        cfg.observations.policy = SharedConstraintTeacherObservations()
        cfg.observations.critic = SharedConstraintTeacherObservations()
        cfg.observations.teacher = SharedConstraintTeacherObservations()
        for group in ("policy", "critic", "teacher"):
            getattr(cfg.observations, group).command.params["self_pad_contact_features"] = (
                action_metadata.get("self_pad_contact_features", False)
            )
    trajectory_only = action_metadata.get("reference_training_mode") == "trajectory"
    cfg.commands.reference.trajectory_reference_only = trajectory_only
    cfg.commands.reference.use_contact_labels = not trajectory_only
    cfg.commands.reference.contact_targets_file = None if trajectory_only else str(contacts_file)
    cfg.commands.reference.achieved_targets_file = (
        None if trajectory_only else action_metadata.get("achieved_targets")
    )
    if action_metadata.get("achieved_targets"):
        cfg.rewards.hand_tracking.func = physical_pose_tracking
    cfg.commands.reference.hold_steps = 30
    from dexfly_interface.hoi.data.mixed_reference import (
        load_reference as load_spider_sequence,
    )

    duration = max(
        float(load_spider_sequence(Path(p)).time[-1]) for p in cfg.commands.reference.sequences
    )
    cfg.episode_length_s = max(5.0, duration + 1.0 + 2 * cfg.sim.dt * cfg.decimation)
    cfg.commands.reference.wrist_lag_max = 0
    cfg.commands.reference.wrist_noise = 0.0
    cfg.commands.reference.random_start = False
    cfg.commands.reference.object_pos_noise = 0.0
    cfg.commands.reference.object_yaw_noise = 0.0
    cfg.rewards.hand_tracking.weight = 1.0
    cfg.rewards.contact = RewardTermCfg(func=contact_retention, weight=1.0)
    if trajectory_only:
        cfg.commands.reference.hold_steps = 0
        cfg.commands.reference.original_clock_grid = True
        cfg.rewards.contact = None
        cfg.rewards.lift = None
        cfg.rewards.object_in_hand = None
        cfg.rewards.hand_tracking.func = physical_pose_tracking
        cfg.rewards.object_tracking = RewardTermCfg(
            func=optional_object_position_tracking,
            weight=4.0,
            params={"command_name": "reference", "std": 0.05},
        )
        cfg.rewards.object_orientation = RewardTermCfg(
            func=object_orientation_tracking, weight=1.0, params={"std": 0.35}
        )
        cfg.rewards.wrist_tracking = RewardTermCfg(
            func=wrist_trajectory_tracking,
            weight=0.5,
            params={"position_std": 0.03, "angle_std": 0.3},
        )
        cfg.terminations.dropped = None
    for event in (cfg.events.robot_friction, cfg.events.object_friction):
        event.params["static_friction_range"] = (1.0, 1.0)
        event.params["dynamic_friction_range"] = (1.0, 1.0)
        event.params["num_buckets"] = 1
    cfg.events.object_mass.params["mass_distribution_params"] = (1.0, 1.0)
    return cfg


def reset_reference_plate(env, env_ids, heights):
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    plate = env.scene["plate"]
    state = plate.data.default_root_state[ids].clone()
    state[:, :3] += env.scene.env_origins[ids]
    tops = torch.tensor(heights, device=env.device)[ids % len(heights)]
    state[:, 2] = env.scene.env_origins[ids, 2] + tops - 0.01
    state[:, 7:] = 0
    plate.write_root_state_to_sim(state, env_ids=ids)


def configure_source_ground(cfg):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    from dexfly_interface.hoi.data.spider_scene import source_ground

    if Path(cfg.commands.reference.sequences[0]).is_file():
        import json

        from isaaclab.assets import RigidObjectCfg

        heights = [
            json.loads(Path(p).read_text())["ground_height_m"]
            for p in cfg.commands.reference.sequences
        ]
        cfg.scene.plate = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Plate",
            spawn=sim_utils.CuboidCfg(
                size=(2.0, 2.0, 0.02),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, heights[0] - 0.01)),
        )
        from isaaclab.managers import EventTermCfg

        cfg.events.reference_plate = EventTermCfg(
            func=reset_reference_plate, mode="reset", params={"heights": heights}
        )
        return
    description = source_ground(cfg.commands.reference.sequences)
    cfg.scene.plate = AssetBaseCfg(
        prim_path="/World/SourceGround",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, description["height_m"])),
    )
    if hasattr(cfg.events, "reference_plate"):
        cfg.events.reference_plate = None
    return description


def configure_physical_reset(cfg):
    configure_source_ground(cfg)
    cfg.commands.reference.clamp_reset_hand_pose = True


def physical_pose_tracking(env, command_name="reference", std=0.3):
    observation = joint_command_observation(env)
    return torch.exp(-((observation[:, :22] - observation[:, 66:]).square().mean(-1)) / std**2)


def interface_command_observation(
    env,
    interface="joint_position",
    fingertip_error_features=False,
    derived_reference_features=None,
    reference_geometry_checkpoint=None,
):
    from dexfly_interface.hoi.benchmark.hand_contact_context import student_context

    command = joint_command_observation(env)
    if interface == "fingertips":
        if not hasattr(env, "_contact_hand_fk"):
            from dexfly_interface.hoi.benchmark.hand_fk import HandFK

            env._contact_hand_fk = HandFK(env.device)
        command = torch.cat(
            (command[:, :66], env._contact_hand_fk(command[:, 66:]).flatten(1)), dim=-1
        )
        if fingertip_error_features:
            command = torch.cat(
                (command, command[:, 66:81] - env._contact_hand_fk(command[:, :22]).flatten(1)),
                dim=-1,
            )
    elif interface != "joint_position":
        raise ValueError("unknown hand interface")
    public = torch.cat((command, student_context(object_context(env))), dim=-1)
    if derived_reference_features:
        if derived_reference_features == "compiled_joint_seed" and not hasattr(
            env, "reference_geometry_prior"
        ):
            from dexfly_interface.hoi.algorithms.dagger_ppo import _FrozenTeacher

            env.reference_geometry_prior = _FrozenTeacher(reference_geometry_checkpoint, env.device)
        from dexfly_interface.hoi.algorithms.reference_student import (
            reference_features,
        )
        from dexfly_interface.hoi.benchmark.hand_fingertip_compiler import (
            FingertipJointCompiler,
        )
        from dexfly_interface.hoi.benchmark.hand_fk import HandFK

        if not hasattr(env, "_contact_reference_fk"):
            env._contact_reference_fk = HandFK(env.device)
        cmd = env.command_manager.get_term("reference")
        limits = cmd.robot.data.soft_joint_pos_limits[0, cmd.hand_ids]
        scale = (limits[:, 1] - limits[:, 0]) / 2
        offset = limits.mean(-1)
        if not hasattr(env, "_contact_reference_compiler"):
            env._contact_reference_compiler = FingertipJointCompiler(
                {"action_scale": scale.tolist(), "action_offset": offset.tolist()}, env.device
            )
        features = reference_features(
            public,
            derived_reference_features,
            env._contact_reference_fk,
            getattr(env, "reference_geometry_prior", None),
            env._contact_reference_compiler,
            scale,
            offset,
        )
        public = torch.cat((public, features), dim=-1)
    return public


@configclass
class ContactStudentObservations(ObservationGroupCfg):
    command = ObservationTermCfg(func=interface_command_observation)

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False


def fingertip_squared_tracking_error(env, command_name="reference"):
    from isaaclab.utils.math import quat_apply_inverse

    from dexfly_interface.hoi.robots.constants import fingertip_body_names

    cmd = env.command_manager.get_term(command_name)
    if not hasattr(env, "_contact_tip_body_ids"):
        env._contact_tip_body_ids = cmd.robot.find_bodies(
            fingertip_body_names(), preserve_order=True
        )[0]
        env._contact_palm_id = cmd.robot.find_bodies("right_hand_C_MC")[0][0]
    goal = interface_command_observation(env, "fingertips")[:, 66:81].reshape(-1, 5, 3)
    palm = cmd.robot.data.body_pos_w[:, env._contact_palm_id]
    orientation = cmd.robot.data.body_quat_w[:, env._contact_palm_id]
    delta = cmd.robot.data.body_pos_w[:, env._contact_tip_body_ids] - palm[:, None, :]
    measured = quat_apply_inverse(
        orientation[:, None, :].expand(-1, 5, -1).reshape(-1, 4), delta.reshape(-1, 3)
    ).reshape(-1, 5, 3)
    return (measured - goal).square().sum(-1).max(-1).values


def fingertip_pose_tracking(env, command_name="reference", std=0.01):
    error = fingertip_squared_tracking_error(env, command_name)
    return torch.exp(-error / std**2) - 15 * error.sqrt()


def mixed_contact_constraint_success(
    env, command_name="reference", role_block_size=1, interface=None
):
    from dexfly_interface.hoi.benchmark.hand_teacher_commands import (
        contact_constraint_success,
    )

    command = joint_command_observation(env)
    joint_error = (command[:, :22] - command[:, 66:88]).square().mean(-1)
    tip_error = fingertip_squared_tracking_error(env, command_name)
    cmd = env.command_manager.get_term(command_name)
    object_now = cmd.object.data.root_pos_w - env.scene.env_origins
    wrist_now = cmd.robot.data.joint_pos[:, cmd.wrist_ids][:, :3]
    object_error = (
        (object_now - wrist_now) - (cmd.object_reference_pos - cmd.wrist_reference[:, :3])
    ).norm(dim=-1)
    required = (torch.arange(env.num_envs, device=env.device) // role_block_size) % 2 == 0
    if interface is not None:
        if interface not in ("joint_position", "fingertips"):
            raise ValueError("unknown contact reward interface")
        required = torch.full_like(required, interface == "joint_position")
    return contact_constraint_success(
        joint_error, tip_error, required, object_error, mdp.contact_forces(env, GRASP_SENSORS)
    ).to(command.dtype)


def compiled_fingertip_teacher_observation(env, shared_commands=False):
    command = joint_command_observation(env)
    if not hasattr(env, "_tip_teacher_compiler"):
        from dexfly_interface.hoi.benchmark.hand_fingertip_compiler import (
            FingertipJointCompiler,
        )

        cmd = env.command_manager.get_term("reference")
        limits = cmd.robot.data.soft_joint_pos_limits[0, cmd.hand_ids]
        env._tip_teacher_compiler = FingertipJointCompiler(
            {
                "action_scale": ((limits[:, 1] - limits[:, 0]) / 2).tolist(),
                "action_offset": limits.mean(-1).tolist(),
            },
            env.device,
        )
    compiler = env._tip_teacher_compiler
    goal = compiler.fk(command[:, 66:])
    seed = command[:, :22]
    if hasattr(env, "teacher_geometry_prior"):
        public = torch.cat((command[:, :66], goal.flatten(1)), dim=-1)
        limits = env.command_manager.get_term("reference").robot.data.soft_joint_pos_limits[
            0, env.command_manager.get_term("reference").hand_ids
        ]
        seed = env.teacher_geometry_prior(public).clamp(-1, 1) * (
            (limits[:, 1] - limits[:, 0]) / 2
        ) + limits.mean(-1)
    interpreted = compiler(seed, goal)
    raw = torch.cat((command[:, :66], interpreted, object_context(env)), dim=-1)
    if shared_commands:
        from dexfly_interface.hoi.benchmark.hand_teacher_commands import (
            shared_teacher_observation,
        )

        return shared_teacher_observation(raw, goal, False)
    return raw


@configclass
class CompiledTipTeacherObservations(ObservationGroupCfg):
    command = ObservationTermCfg(func=compiled_fingertip_teacher_observation)

    def __post_init__(self):
        self.concatenate_terms = True
        self.enable_corruption = False


def configure_contact_student(
    cfg, contacts_file, robot_usd, teacher_metadata, interface, compile_fingertips=False
):
    configure_contact_teacher(
        cfg,
        contacts_file,
        robot_usd,
        teacher_metadata,
        physical_reset=teacher_metadata.get("reset_hand_pose_policy")
        == "clamped_reference_achieved",
    )
    cfg.observations.policy = ContactStudentObservations()
    cfg.observations.policy.command.params = {
        "interface": interface,
        "fingertip_error_features": teacher_metadata.get("fingertip_error_features", False),
    }
    if interface == "fingertips":
        cfg.rewards.hand_tracking.func = fingertip_pose_tracking
        cfg.rewards.hand_tracking.params = {"command_name": "reference", "std": 0.01}
    shared = teacher_metadata.get("shared_teacher_commands", False) or teacher_metadata.get(
        "teacher_shared_commands", False
    )
    if shared and interface == "fingertips":
        compile_fingertips = True
    if compile_fingertips:
        if interface != "fingertips":
            raise ValueError("tip compilation requires the fingertip interface")
        cfg.observations.teacher = CompiledTipTeacherObservations()
        cfg.observations.teacher.command.params = {"shared_commands": shared}
        if shared:
            cfg.observations.critic = CompiledTipTeacherObservations()
            cfg.observations.critic.command.params = {"shared_commands": True}
    return cfg


def optional_object_position_tracking(env, command_name="reference", std=0.05):
    return mdp.object_position_tracking(
        env, command_name=command_name, std=std
    ) * cmd_object_present(env).squeeze(-1)


def object_orientation_tracking(env, std=0.35):
    cmd = env.command_manager.get_term("reference")
    actual = cmd.object.data.root_quat_w
    target = cmd.object_reference_quat
    actual = actual / actual.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    target = target / target.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    angle = 2 * torch.acos((actual * target).sum(-1).abs().clamp(max=1.0))
    return torch.exp(-angle.square() / std**2) * cmd.object_present.float()


def wrist_trajectory_tracking(env, position_std=0.03, angle_std=0.3):
    cmd = env.command_manager.get_term("reference")
    actual = cmd.robot.data.joint_pos[:, cmd.wrist_ids]
    error = actual - cmd.wrist_reference
    angular = torch.atan2(torch.sin(error[:, 3:]), torch.cos(error[:, 3:]))
    return torch.exp(
        -error[:, :3].square().sum(-1) / position_std**2 - angular.square().sum(-1) / angle_std**2
    )
