"""Bounded wrist residuals and modest teacher domain randomization."""

import torch
from isaaclab.envs import mdp
from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from dexfly_interface.hoi.robots.constants import hand_joint_names
from dexfly_interface.hoi.robots.sharpa_floating import wrist_joint_names


class WristResidualAction(JointPositionAction):
    def process_actions(self, actions):
        # A bounded offset from the current reference, never an integrated drift.
        super().process_actions(actions.clamp(-1.0, 1.0))

    def apply_actions(self):
        cmd = self._env.command_manager.get_term("reference")
        self._asset.set_joint_position_target(
            cmd.wrist_reference + self.processed_actions, joint_ids=self._joint_ids
        )

    @torch.inference_mode()
    def reset(self, env_ids=None):
        super().reset(env_ids)
        self._processed_actions[env_ids] = 0.0


@configclass
class WristResidualActionCfg(JointPositionActionCfg):
    class_type = WristResidualAction


from dexfly_interface.hoi.benchmark.tactile_observation import bounded_force_score


def object_contact_force_reward(env, threshold_N=5.0, penalty_threshold_N=20.0):
    # Object-filtered forces: hand self-contact and ground are not grasp reward.
    forces = torch.stack(
        [
            env.scene["actor_tactile_" + f].data.force_matrix_w[:, 0].sum(1)
            for f in ("thumb", "index", "middle", "ring", "pinky")
        ],
        1,
    )
    cmd = env.command_manager.get_term("reference")
    return (
        bounded_force_score(forces, threshold_N, penalty_threshold_N).mean(-1) * cmd.object_present
    )


def configure_control_adaptation(
    cfg,
    *,
    wrist_residual=False,
    dr=False,
    force_threshold_N=None,
    wrist_translation_m=0.03,
    wrist_rotation_rad=0.15,
    force_penalty_threshold_N=20.0,
    dr_profile=None,
):
    if wrist_residual:
        names = wrist_joint_names("right")
        cfg.actions.wrist_residual = WristResidualActionCfg(
            asset_name="robot",
            joint_names=names,
            preserve_order=True,
            use_default_offset=False,
            offset=0.0,
            scale=dict(
                zip(names, [wrist_translation_m] * 3 + [wrist_rotation_rad] * 3, strict=False)
            ),
        )
    if dr:
        poseobs = dr_profile == "poseobs"
        if dr_profile not in (None, "poseobs"):
            raise ValueError("Unknown control DR profile")
        # poseobs models elastomer and object contact separately; metal stays at its nominal low friction.
        if poseobs:
            cfg.events.robot_friction.params.update(
                static_friction_range=(0.1, 0.1), dynamic_friction_range=(0.1, 0.1), num_buckets=1
            )
            cfg.events.fingertip_friction = EventTermCfg(
                func=mdp.randomize_rigid_body_material,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=".*elastomer"),
                    "static_friction_range": (0.8, 2.0),
                    "dynamic_friction_range": (0.8, 2.0),
                    "restitution_range": (0.0, 0.0),
                    "num_buckets": 16,
                },
            )
            object_friction = (0.5, 1.25)
            gain_range = (0.5, 2.0)
            cfg.events.object_com = EventTermCfg(
                func=randomize_object_com, mode="startup", params={"offset_m": 0.02}
            )
            cfg.events.wrist_pd = EventTermCfg(
                func=mdp.randomize_actuator_gains,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=wrist_joint_names("right")),
                    "stiffness_distribution_params": (0.8, 1.2),
                    "damping_distribution_params": (0.8, 1.2),
                    "operation": "scale",
                    "distribution": "uniform",
                },
            )
        else:
            cfg.events.robot_friction.params.update(
                static_friction_range=(0.8, 1.2), dynamic_friction_range=(0.8, 1.2), num_buckets=16
            )
            object_friction = (0.8, 1.2)
            gain_range = (0.8, 1.2)
        cfg.events.object_friction.params.update(
            static_friction_range=object_friction,
            dynamic_friction_range=object_friction,
            num_buckets=16,
        )
        cfg.events.object_mass.params["mass_distribution_params"] = (0.8, 1.2)
        cfg.events.control_pd = EventTermCfg(
            func=mdp.randomize_actuator_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=hand_joint_names("right") if poseobs else None
                ),
                "stiffness_distribution_params": gain_range,
                "damping_distribution_params": gain_range,
                "operation": "scale",
                "distribution": "uniform",
            },
        )
    cfg.teacher_observation_dr = dr
    cfg.teacher_force_noise_std = 0.2 if dr and dr_profile == "poseobs" else 0.1
    if force_threshold_N is not None:
        if force_threshold_N <= 0 or not torch.isfinite(torch.tensor(force_threshold_N)):
            raise ValueError("Force threshold must be finite and positive")
        if force_penalty_threshold_N < force_threshold_N or not torch.isfinite(
            torch.tensor(force_penalty_threshold_N)
        ):
            raise ValueError(
                "Penalty threshold must be finite and at least the reward saturation threshold"
            )
        cfg.rewards.bounded_contact_force = RewardTermCfg(
            func=object_contact_force_reward,
            weight=0.1,
            params={
                "threshold_N": force_threshold_N,
                "penalty_threshold_N": force_penalty_threshold_N,
            },
        )
        for f in ("thumb", "index", "middle", "ring", "pinky"):
            getattr(cfg.scene, "actor_tactile_" + f).filter_prim_paths_expr = [
                "{ENV_REGEX_NS}/Object"
            ]
    return cfg


def randomize_object_com(env, env_ids, offset_m=0.02):
    command = env.command_manager.get_term("reference")
    ids = (
        torch.arange(env.num_envs, device=command.env_episode.device)
        if env_ids is None
        else env_ids.to(command.env_episode.device)
    )
    ids = ids[command.object_present[ids].bool()].cpu()
    if not len(ids):
        return
    asset = env.scene["object"]
    coms = asset.root_physx_view.get_coms().clone()
    offset = torch.empty(len(ids), 3).uniform_(-offset_m, offset_m)
    if coms.ndim == 2:
        coms[ids, :3] += offset
    else:
        coms[ids, :, :3] += offset[:, None, :]
    asset.root_physx_view.set_coms(coms, ids)


def randomize_dexcanvas_mass(env, env_ids, mass_range_kg=(0.01, 0.15)):
    """Uniform absolute mass, only for DexCanvas; inertia follows nominal mass."""
    import json
    from pathlib import Path

    command = env.command_manager.get_term("reference")
    if not hasattr(env, "_dexcanvas_mass_episode_mask"):
        env._dexcanvas_mass_episode_mask = torch.tensor(
            [
                json.loads(Path(path).read_text())["kind"] == "dexcanvas"
                for path in command.cfg.sequences
            ],
            device=command.env_episode.device,
        )
    ids = (
        torch.arange(env.num_envs, device=command.env_episode.device)
        if env_ids is None
        else env_ids.to(command.env_episode.device)
    )
    ids = ids[env._dexcanvas_mass_episode_mask[command.env_episode[ids]]].cpu()
    if not len(ids):
        return
    asset = env.scene["object"]
    masses = asset.root_physx_view.get_masses()
    nominal = asset.data.default_mass.cpu()
    total = torch.empty(len(ids), 1).uniform_(*mass_range_kg)
    masses[ids] = nominal[ids] * total / nominal[ids].sum(-1, keepdim=True)
    asset.root_physx_view.set_masses(masses, ids)
    inertias = asset.root_physx_view.get_inertias()
    ratio = total / nominal[ids].sum(-1, keepdim=True)
    inertias[ids] = asset.data.default_inertia.cpu()[ids] * ratio
    asset.root_physx_view.set_inertias(inertias, ids)


def configure_dexcanvas_mass_dr(cfg, mass_range_kg):
    low, high = map(float, mass_range_kg)
    if not 0 < low <= high < float("inf"):
        raise ValueError("DexCanvas mass DR requires finite positive ordered bounds")
    cfg.dexcanvas_mass_dr_kg = (low, high)
    cfg.events.dexcanvas_mass = EventTermCfg(
        func=randomize_dexcanvas_mass, mode="startup", params={"mass_range_kg": (low, high)}
    )


def randomize_object_mass(env, env_ids, mass_range_kg=(0.01, 0.15)):
    """All HOI sources: absolute mass DR with matching inertia; skip free hand."""
    command = env.command_manager.get_term("reference")
    ids = (
        torch.arange(env.num_envs, device=command.env_episode.device)
        if env_ids is None
        else env_ids.to(command.env_episode.device)
    )
    ids = ids[command.object_present[ids].bool()].cpu()
    if not len(ids):
        return
    asset = env.scene["object"]
    nominal = asset.data.default_mass.cpu()
    total = torch.empty(len(ids), 1).uniform_(*mass_range_kg)
    ratio = total / nominal[ids].sum(-1, keepdim=True)
    masses = asset.root_physx_view.get_masses()
    masses[ids] = nominal[ids] * ratio
    asset.root_physx_view.set_masses(masses, ids)
    inertias = asset.root_physx_view.get_inertias()
    inertias[ids] = asset.data.default_inertia.cpu()[ids] * ratio
    asset.root_physx_view.set_inertias(inertias, ids)


def configure_object_mass_dr(cfg, mass_range_kg):
    low, high = map(float, mass_range_kg)
    if not 0 < low <= high < float("inf"):
        raise ValueError("Object mass DR requires finite positive ordered bounds")
    cfg.object_mass_dr_kg = (low, high)
    # Supersede a source-specific event if a caller previously installed it.
    if hasattr(cfg.events, "dexcanvas_mass"):
        cfg.events.dexcanvas_mass = None
    cfg.events.object_mass_startup = EventTermCfg(
        func=randomize_object_mass, mode="startup", params={"mass_range_kg": (low, high)}
    )
    cfg.events.object_mass_reset = EventTermCfg(
        func=randomize_object_mass, mode="reset", params={"mass_range_kg": (low, high)}
    )
