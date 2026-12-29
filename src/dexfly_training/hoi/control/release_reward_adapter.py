"""Opt-in Release rewards for the restored single-hand Tracking environment."""

import json
import os
from pathlib import Path

import numpy as np
import torch

from . import release_rewards as formula
from .geometry import conjugate, intrinsic_xyz_quaternion, rotate


def usd_vertices(path):
    """Visual mesh vertices in rigid object coordinates (no convex-hull resampling).

    Like Release Chamfer, this computes distance to vertices, NOT triangles.
    Collision-only USDs use their mesh vertices and report that fallback.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError(f"Cannot open object USD: {path}")
    root = stage.GetDefaultPrim()
    if not root.IsValid():
        raise ValueError(f"Object USD requires a default prim: {path}")
    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(root).GetInverse()
    visual, collision = [], []
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
        if points.size == 0:
            continue
        transform = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse).T
        points = points @ transform[:3, :3].T + transform[:3, 3]
        is_collision = (
            prim.HasAPI(UsdPhysics.CollisionAPI) or "collision" in str(prim.GetPath()).lower()
        )
        (collision if is_collision else visual).append(points)
    parts = visual or collision
    if not parts:
        raise ValueError(f"No mesh vertices in {path}")
    points = np.concatenate(parts).astype(np.float32)
    if not np.isfinite(points).all():
        raise ValueError(f"Nonfinite mesh vertices in {path}")
    return points, "visual_vertices" if visual else "collision_vertices"


def initialize(env):
    if hasattr(env, "_release_body_ids"):
        return
    from scipy.spatial import cKDTree

    from dexfly_training.hoi.benchmark.hand_fk import HandFK

    from .environment import _init

    _init(env)
    cmd = env.command_manager.get_term("reference")
    ids, names = cmd.robot.find_bodies(list(formula.LINKS), preserve_order=True)
    if tuple(names) != formula.LINKS:
        raise ValueError(f"Release hand body mapping incomplete: {names}")
    env._release_body_ids = ids
    distances = torch.full((*cmd.ref_hand.shape[:2], 5), float("inf"), device=env.device)
    fk = HandFK("cpu")
    report = []
    geometry = {}
    for i, (record, episode) in enumerate(zip(env.v1_records, cmd.episodes, strict=False)):
        if not episode.object_present:
            report.append({"key": record["key"], "object_present": False})
            continue
        path = record.get("object_usd")
        if not path and record.get("object_urdf"):
            converted = os.environ.get("SHARPA_PRECONVERTED_OBJECTS")
            if converted:
                path = json.loads(Path(converted).read_text()).get(record["object_urdf"])
        if not path:
            raise ValueError(f"Release reward requires descriptor object_usd: {record['key']}")
        if path not in geometry:
            vertices, source = usd_vertices(path)
            geometry[path] = cKDTree(vertices), source, len(vertices)
        tree, source, count = geometry[path]
        n = int(cmd.valid_steps[i])
        values = []
        for start in range(0, n, 256):
            stop = min(start + 256, n)
            q = cmd.ref_hand[i, start:stop].cpu()
            wrist = cmd.ref_wrist[i, start:stop].cpu()
            tips = fk(q)
            wrist_quat = intrinsic_xyz_quaternion(wrist[:, 3:])
            world = (
                rotate(wrist_quat[:, None].expand(-1, 5, -1), tips)
                + wrist[:, None, :3]
                + tips.new_tensor([0.0, 0.0, 0.2])
            )
            obj_p = cmd.ref_object_pos[i, start:stop].cpu()
            obj_q = cmd.ref_object_quat[i, start:stop].cpu()[:, [1, 2, 3, 0]]
            local = rotate(conjugate(obj_q)[:, None].expand(-1, 5, -1), world - obj_p[:, None])
            dist, _ = tree.query(local.numpy().reshape(-1, 3))
            values.append(dist.reshape(-1, 5))
        value = np.concatenate(values).astype(np.float32)
        distances[i, :n] = torch.as_tensor(value, device=env.device)
        distances[i, n:] = distances[i, n - 1]
        report.append(
            {
                "key": record["key"],
                "object_present": True,
                "object_usd": path,
                "distance_geometry": source,
                "vertex_count": count,
                "frames": n,
                "min_distance_m": value.min(0).tolist(),
                "fraction_weight_positive": (value < 0.015).mean(0).tolist(),
            }
        )
        if (i + 1) % 100 == 0:
            print(f"[ReleaseContact] reference distances {i + 1}/{len(env.v1_records)}", flush=True)
    env._release_reference_distance = distances
    if getattr(env.cfg, "v1_release_reward_log_dir", None):
        folder = Path(env.cfg.v1_release_reward_log_dir)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "release_reference_contact.json").write_text(json.dumps(report, indent=2) + "\n")


def _state(env):
    initialize(env)
    cmd = env.command_manager.get_term("reference")
    # Reward uses current, unmasked reference; observation masks never mask rewards.
    distance = env._release_reference_distance[cmd.env_episode, cmd.time_step]
    return cmd, distance


def hand_reward(env):
    cmd, _ = _state(env)
    robot = cmd.robot
    target_local = env.v1_fk.link_poses(cmd.hand_reference, formula.LINKS)[..., :3, 3]
    actual_world = robot.data.body_pos_w[:, env._release_body_ids]
    value = torch.zeros(env.num_envs, device=env.device)
    if env.cfg.v1_release_absolute:
        wrist = cmd.wrist_reference
        q = intrinsic_xyz_quaternion(wrist[:, 3:])
        target_world = rotate(q[:, None].expand(-1, len(formula.LINKS), -1), target_local)
        target_world += (wrist[:, :3] + wrist.new_tensor([0.0, 0.0, 0.2]) + env.scene.env_origins)[
            :, None
        ]
        value += 2.0 * formula.hand_tracking(actual_world, target_world)
    if env.cfg.v1_release_relative:
        palm = env.v1_palm_id
        p = robot.data.body_pos_w[:, palm]
        q = robot.data.body_quat_w[:, palm][:, [1, 2, 3, 0]]
        actual_local = rotate(
            conjugate(q)[:, None].expand(-1, len(formula.LINKS), -1), actual_world - p[:, None]
        )
        value += formula.hand_tracking(actual_local, target_local)
    return value


def contact_reward(env):
    cmd, distance = _state(env)
    # Release reads net_forces_w of the five elastomers, not per-link load sums
    # and not the friction-augmented actor observation.
    force = torch.stack(
        [env.scene["actor_tactile_" + f].data.net_forces_w.sum(1) for f in formula.FINGERS], 1
    )
    return formula.finger_contact(force, distance) * cmd.object_present


def stability_reward(env):
    cmd, distance = _state(env)
    velocity = cmd.robot.data.body_lin_vel_w[:, env._release_body_ids[:5]]
    return (
        formula.no_slip(velocity, env.scene["object"].data.root_lin_vel_w, distance)
        * cmd.object_present
    )


def excessive_force_penalty(env):
    # Preserve the pre-existing >20 N safety penalty separately from Release.
    cmd, _ = _state(env)
    force = torch.stack(
        [env.scene["actor_tactile_" + f].data.force_matrix_w[:, 0].sum(1) for f in formula.FINGERS],
        1,
    )
    return ((force.norm(dim=-1) - 20.0).clamp_min(0.0) / 20.0).square().mean(
        -1
    ) * cmd.object_present


def configure(cfg, settings, log_dir):
    from isaaclab.managers import RewardTermCfg

    options = settings.get("release_hand_contact_rewards")
    if not options or not options.get("enabled", False):
        return
    if settings.get("reward_mode", "standard") != "standard":
        raise ValueError(
            "Release hand/contact rewards require reward_mode: standard (not object_only)"
        )
    if settings.get("task_mode", "trajectory") != "trajectory":
        raise ValueError("Release reference-contact rewards currently support trajectory mode")
    cfg.v1_release_absolute = bool(options.get("absolute_hand_tracking", True))
    cfg.v1_release_relative = bool(options.get("relative_hand_tracking", False))
    cfg.v1_release_reward_log_dir = str(log_dir) if log_dir else None
    cfg.rewards.hand_tracking = RewardTermCfg(func=hand_reward, weight=1.0)
    cfg.rewards.bounded_contact_force = None
    cfg.rewards.slip = None
    cfg.rewards.release_finger_contact = RewardTermCfg(func=contact_reward, weight=3.0)
    cfg.rewards.release_no_slip = RewardTermCfg(func=stability_reward, weight=0.5)
    cfg.rewards.excessive_contact_force = RewardTermCfg(func=excessive_force_penalty, weight=-0.1)
