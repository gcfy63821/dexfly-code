"""Native references for mixed HOI / object-free command tracking.

Descriptors point to source files; they do not invent executed controls or labels.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from ..robots.constants import hand_joint_names
from .handedness import joint_order, normalized_names, resolve_hand_side, with_array_side
from .reference_dataset import read_descriptor, validate_episode
from .spider import load_spider_sequence


def descriptor(path):
    path = Path(path)
    return read_descriptor(path) if path.is_file() and path.suffix == ".json" else None


def load_reference(path, expected_side=None):
    record = descriptor(path)
    if record is None:
        episode = load_spider_sequence(path)
        episode.object_present = True
        return validate_episode(episode, expected_side)
    if record["kind"] == "dexonomy":
        from .dexonomy import load_dexonomy

        return validate_episode(load_dexonomy(record), expected_side)
    if record["kind"] == "dexterhand":
        from .dexterhand import load_dexterhand

        return validate_episode(load_dexterhand(record), expected_side)
    if record["kind"] == "dexcanvas":
        from .dexcanvas import load_dexcanvas

        return validate_episode(load_dexcanvas(record), expected_side)
    if record["kind"] == "grab":
        from .grab import load_grab

        return validate_episode(load_grab(record), expected_side)
    if record["kind"] == "spider":
        explicit_side = (
            resolve_hand_side(record)
            if any(k in record for k in ("hand_side", "side", "joint_names"))
            else None
        )
        episode = load_spider_sequence(record["reference"], side=explicit_side)
        episode.object_present = True
        return validate_episode(episode, expected_side)
    with np.load(record["reference"]) as data:
        time = data["time_s"].copy()
        file_names = data["joint_names"].tolist() if "joint_names" in data else None
        if file_names is not None and record.get("joint_names") is not None:
            if normalized_names(file_names) != normalized_names(record["joint_names"]):
                raise ValueError(f"Descriptor/NPZ joint order disagrees: {path}")
        side, order = joint_order(with_array_side(record, data), file_names)
        if record["kind"] == "quick_hoi":
            q = data["joint_reference_rad"].copy()
            palm = data["world_palm_reference_SE3"]
            obj = data["world_object_reference_SE3"]
            wrist = np.c_[
                palm[:, :3, 3]
                - np.asarray(record.get("palm_zero_joint_offset_m", [0.0, 0.0, 0.2])),
                np.unwrap(Rotation.from_matrix(palm[:, :3, :3]).as_euler("XYZ"), axis=0),
            ]
            object_pos = obj[:, :3, 3].copy()
            object_quat = Rotation.from_matrix(obj[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
        elif record["kind"] == "free_hand":
            q = data["joint_position_rad"].copy()
            wrist = np.tile([0.0, 0.0, 0.3, 0.0, 0.0, 0.0], (len(time), 1))
            object_pos = np.tile([0.0, 0.0, -10.0], (len(time), 1))
            object_quat = np.tile([1.0, 0.0, 0.0, 0.0], (len(time), 1))
        else:
            raise ValueError(f"Unknown reference kind: {record['kind']}")
    if q.ndim != 2 or q.shape[1] != 22:
        raise ValueError(f"Expected 22 joint columns: {path}")
    q = q[:, order]
    time = time - time[0]
    if len(time) < 2 or not (np.diff(time) > 0).all() or q.shape != (len(time), 22):
        raise ValueError(f"Invalid reference timeline/joints: {path}")
    if not all(np.isfinite(v).all() for v in (q, time, wrist, object_pos, object_quat)):
        raise ValueError(f"Nonfinite reference: {path}")
    # Duck-compatible reference fields. q is a desired pose, never an action label.
    return validate_episode(
        SimpleNamespace(
            source=record["kind"],
            sequence=record["key"],
            hand_q=q,
            hand_ctrl_applied=q,
            wrist_ctrl=wrist,
            object_pos=object_pos,
            object_quat=object_quat,
            time=time,
            object_present=record["kind"] != "free_hand",
            hand_side=side,
            joint_names=tuple(hand_joint_names(side)),
        ),
        expected_side,
    )


def allocation_counts(num_envs, num_references):
    if num_references < 1 or num_envs < 1:
        raise ValueError("Reference and environment counts must be positive")
    if num_envs < num_references:
        raise ValueError(
            f"{num_references} references require at least {num_references} environments "
            "because scene assets are bound per reference; use a smaller explicit manifest for smoke tests"
        )
    return np.bincount(np.arange(num_envs) % num_references, minlength=num_references)
