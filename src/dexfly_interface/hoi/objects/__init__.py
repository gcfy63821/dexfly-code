"""Manipulated-object spawn configs for descriptor-provided asset paths."""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils


def resolve_object_asset_path(asset_path: str) -> str:
    """Use the resolved asset supplied by the cleaned-data descriptor."""
    if os.path.isfile(asset_path):
        return asset_path
    raise FileNotFoundError(f"object asset not found: {asset_path}")


def box_spawn_cfg(size: tuple[float, float, float], mass: float = 0.05):
    """Spawn cfg for a procedural cuboid of exact dimensions.

    Data augmentation over box shapes does not need mesh editing. A cuboid is
    fully described by three numbers, and Isaac Lab builds the collision
    approximation and the inertia tensor from them exactly -- whereas scaling a
    scanned mesh per axis has to fight the convex decomposition and the
    authored scale op. The demonstrations' `cube_small` is 3.2 x 4.0 x 6.0 cm,
    so a box is also a faithful stand-in for it.

    Kept beside `object_spawn_cfg` rather than inside it: an npz either names an
    asset or declares a size, and mixing the two would make it ambiguous which
    geometry a checkpoint was trained against.
    """
    return sim_utils.CuboidCfg(
        size=tuple(float(v) for v in size),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            kinematic_enabled=False,
            disable_gravity=False,
            enable_gyroscopic_forces=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
            sleep_threshold=0.005,
            stabilization_threshold=0.0025,
            max_depenetration_velocity=1000.0,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(
            collision_enabled=True, contact_offset=0.002, rest_offset=0.0
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=mass),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.45, 0.75)),
    )


def object_spawn_cfg(asset_path: str, scale: float = 1.0, mass: float = 0.05):
    """Spawn cfg for one demo's manipulated object.

    Accepts either the hand-authored ``tool.usd`` (better collision approximation,
    preferred by the legacy loader) or the auto-generated ``.urdf`` wrapper around
    ``cleaned_mesh_10000.obj``; the branch mirrors what the legacy env does.
    """
    asset_path = resolve_object_asset_path(asset_path)

    common = dict(
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            kinematic_enabled=False,
            disable_gravity=False,
            enable_gyroscopic_forces=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
            sleep_threshold=0.005,
            stabilization_threshold=0.0025,
            max_depenetration_velocity=1000.0,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(
            collision_enabled=True, contact_offset=0.002, rest_offset=0.0
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=mass),
        scale=(scale, scale, scale),
    )

    if asset_path.endswith(".usd") or asset_path.endswith(".usda"):
        return sim_utils.UsdFileCfg(usd_path=asset_path, **common)
    return sim_utils.UrdfFileCfg(asset_path=asset_path, fix_base=False, joint_drive=None, **common)


def object_id_from_urdf(asset_path: str) -> str:
    """``.../models/<object_id>/cleaned_mesh_10000.urdf`` -> ``<object_id>``."""
    return os.path.basename(os.path.dirname(asset_path))
