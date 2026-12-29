"""Optional fixed support objects from RoboTool, sharing the reference's spatial transform."""

import json
from pathlib import Path


def configure_auxiliary_objects(cfg):
    records = [
        json.loads(Path(p).read_text()) if Path(p).is_file() else {}
        for p in cfg.commands.reference.sequences
    ]
    specs = [r.get("auxiliary_object") for r in records]
    if not any(specs):
        return
    import isaaclab.sim as sim
    from isaaclab.assets import RigidObjectCfg

    rigid = sim.RigidBodyPropertiesCfg(
        kinematic_enabled=True,
        disable_gravity=True,
        solver_position_iteration_count=8,
        solver_velocity_iteration_count=0,
        max_depenetration_velocity=1.0,
    )
    assets = []
    for spec in specs:
        if spec:
            scale = float(spec["scale"])
            assets.append(
                sim.UsdFileCfg(
                    usd_path=spec["object_usd"],
                    scale=(scale,) * 3,
                    rigid_props=rigid,
                    collision_props=sim.CollisionPropertiesCfg(
                        collision_enabled=True, contact_offset=0.002, rest_offset=0.0
                    ),
                    mass_props=sim.MassPropertiesCfg(mass=0.5),
                )
            )
        else:
            assets.append(
                sim.SphereCfg(
                    radius=0.001,
                    rigid_props=rigid,
                    collision_props=sim.CollisionPropertiesCfg(collision_enabled=False),
                    mass_props=sim.MassPropertiesCfg(mass=0.5),
                )
            )
    cfg.scene.auxiliary_object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/AuxiliaryObject",
        spawn=sim.MultiAssetSpawnerCfg(assets_cfg=assets, random_choice=False),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -10.0)),
    )


def reset_auxiliary_objects(command, ids):
    env = command._env
    if "auxiliary_object" not in env.scene._rigid_objects:
        return
    import torch

    if not hasattr(command, "auxiliary_positions"):
        specs = [
            json.loads(Path(p).read_text()).get("auxiliary_object") if Path(p).is_file() else None
            for p in command.cfg.sequences
        ]
        command.auxiliary_present = torch.tensor(
            [s is not None for s in specs], device=command.device
        )
        command.auxiliary_positions = torch.tensor(
            [s["position_m"] if s else [0.0, 0.0, -10.0] for s in specs], device=command.device
        )
        command.auxiliary_quaternions = torch.tensor(
            [s["quaternion_wxyz"] if s else [1.0, 0.0, 0.0, 0.0] for s in specs],
            device=command.device,
        )
    episode = command.env_episode[ids]
    present = command.auxiliary_present[episode]
    support = env.scene["auxiliary_object"]
    state = support.data.default_root_state[ids].clone()
    pos = command.spatial_position(command.auxiliary_positions[episode], ids)
    state[:, :3] = (
        torch.where(present[:, None], pos, torch.tensor([0.0, 0.0, -10.0], device=command.device))
        + env.scene.env_origins[ids]
    )
    state[:, 3:7] = command.spatial_orientation(command.auxiliary_quaternions[episode], ids)
    state[:, 7:] = 0.0
    support.write_root_state_to_sim(state, env_ids=ids)
