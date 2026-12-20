"""One pose-reference dataset interface for all HOI sources and free hand motion."""

import json
from pathlib import Path

import numpy as np

from ..robots.constants import hand_joint_names
from .handedness import require_side, resolve_hand_side

PATH_FIELDS = ("reference", "quality_reference", "object_usd", "object_urdf")


def read_manifest(manifest):
    if isinstance(manifest, (str, Path)):
        manifest = Path(manifest).resolve()
        entries = json.loads(manifest.read_text())
        base = manifest.parent
    else:
        entries, base = list(manifest), Path.cwd()
    if not isinstance(entries, list):
        raise ValueError("Expected a list of reference descriptor paths")
    return [str((base / Path(entry)).resolve()) for entry in entries]


def read_descriptor(path):
    path = Path(path).resolve()
    record = json.loads(path.read_text())
    for field in PATH_FIELDS:
        if record.get(field):
            record[field] = str((path.parent / Path(record[field])).resolve())
    if record.get("kind") == "free_hand":
        # Legacy free_hand already denotes free motion; reject contradictory labels.
        record.setdefault("task_semantics", "FREE_HAND_MOTION")
        if record["task_semantics"] != "FREE_HAND_MOTION":
            raise ValueError(f"Free hand reference must declare FREE_HAND_MOTION: {path}")
    return record


def validate_episode(episode, expected_side=None):
    side = resolve_hand_side(
        {"hand_side": getattr(episode, "hand_side", None)}, getattr(episode, "joint_names", None)
    )
    require_side(side, expected_side)
    episode.hand_side = side
    episode.joint_names = tuple(hand_joint_names(side))
    n = len(episode.time)
    shapes = {
        "time": (n,),
        "hand_q": (n, 22),
        "wrist_ctrl": (n, 6),
        "object_pos": (n, 3),
        "object_quat": (n, 4),
    }
    for field, shape in shapes.items():
        value = np.asarray(getattr(episode, field))
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"{episode.sequence}: invalid {field}, expected {shape}")
    if n < 2 or not (np.diff(episode.time) > 0).all():
        raise ValueError(f"{episode.sequence}: invalid reference timeline")
    if not np.allclose(np.linalg.norm(episode.object_quat, axis=-1), 1.0, atol=0.01):
        raise ValueError(f"{episode.sequence}: object quaternion must be unit wxyz")
    return episode


class ReferenceDataset:
    """Lazy native loading. No force/contact labels or executed-action assumptions."""

    def __init__(self, manifest, expected_side=None):
        self.expected_side = expected_side
        self.paths = read_manifest(manifest)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        from .mixed_reference import load_reference

        record = read_descriptor(self.paths[index])
        episode = load_reference(self.paths[index], expected_side=self.expected_side)
        return dict(
            key=record["key"],
            source=record["kind"],
            hand_side=episode.hand_side,
            joint_names=episode.joint_names,
            source_group=record.get(
                "source_group", record.get("source_sequence_id", record["key"])
            ),
            object_category=record.get("object_model_id"),
            object_usd=record.get("object_usd"),
            object_present=bool(episode.object_present),
            task_semantics=record.get("task_semantics", "HOI_POSE_REFERENCE"),
            time_s=np.asarray(episode.time, dtype=np.float32),
            joint_position_rad=np.asarray(episode.hand_q, dtype=np.float32),
            wrist_position_euler=np.asarray(episode.wrist_ctrl, dtype=np.float32),
            object_position_m=np.asarray(episode.object_pos, dtype=np.float32),
            object_quaternion_wxyz=np.asarray(episode.object_quat, dtype=np.float32),
        )


def collate_references(rows):
    import torch

    if not rows:
        raise ValueError("Cannot collate an empty reference batch")
    lengths = torch.tensor([len(row["time_s"]) for row in rows])
    width = int(lengths.max())
    result = {}
    for key in (
        "time_s",
        "joint_position_rad",
        "wrist_position_euler",
        "object_position_m",
        "object_quaternion_wxyz",
    ):
        result[key] = torch.from_numpy(
            np.stack(
                [
                    np.pad(
                        row[key],
                        [(0, width - len(row[key]))] + [(0, 0)] * (row[key].ndim - 1),
                        mode="edge",
                    )
                    for row in rows
                ]
            )
        )
    valid = torch.arange(width)[None, :] < lengths[:, None]
    present = torch.tensor([row["object_present"] for row in rows], dtype=torch.bool)
    result.update(
        lengths=lengths,
        valid_mask=valid,
        object_present=present,
        object_valid_mask=valid & present[:, None],
    )
    for key in ("key", "source", "source_group", "object_category", "object_usd", "task_semantics"):
        result[key] = [row[key] for row in rows]
    result["hand_side"] = [row.get("hand_side", "right") for row in rows]
    result["joint_names"] = [
        row.get("joint_names", tuple(hand_joint_names(side)))
        for row, side in zip(rows, result["hand_side"], strict=False)
    ]
    return result
