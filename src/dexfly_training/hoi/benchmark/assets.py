"""Explicit prepared-USD selection, retaining the local robot physics settings."""

from pathlib import Path


def saved_actuator_settings(env_yaml):
    """Read plain saved settings, allowing Isaac's tuple representation."""
    import yaml

    class SettingsLoader(yaml.SafeLoader):
        pass

    SettingsLoader.add_constructor(
        "tag:yaml.org,2002:python/tuple",
        lambda loader, node: tuple(loader.construct_sequence(node, deep=True)),
    )
    config = yaml.load(Path(env_yaml).read_text(), Loader=SettingsLoader)
    robot = config["robot_cfg"] if "robot_cfg" in config else config["scene"]["robot"]
    return robot["actuators"]


def use_robot_usd(env_cfg, path):
    from isaaclab.sim import UsdFileCfg

    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    old = env_cfg.scene.robot.spawn
    env_cfg.scene.robot.spawn = UsdFileCfg(
        usd_path=str(resolved),
        rigid_props=old.rigid_props,
        articulation_props=old.articulation_props,
        collision_props=old.collision_props,
        mass_props=old.mass_props,
        activate_contact_sensors=old.activate_contact_sensors,
        copy_from_source=old.copy_from_source,
    )


def scene_filtered_pairs(env):
    """Read composed runtime relationships, including cloned robot paths."""
    from isaaclab.sim import get_current_stage

    stage = get_current_stage()
    result = {}
    for index in range(env.num_envs):
        robot = stage.GetPrimAtPath(f"/World/envs/env_{index}/Robot")
        from pxr import Usd

        pairs = []
        for prim in Usd.PrimRange(robot):
            relation = prim.GetRelationship("physics:filteredPairs")
            if relation:
                pairs.extend((str(prim.GetPath()), str(target)) for target in relation.GetTargets())
        result[str(index)] = pairs
    return result
