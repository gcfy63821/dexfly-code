"""GRAB whole-sequence human sources and retargeted Sharpa references.

Fit/contact diagnostics do not silently trim sequences. Human contact labels,
when present upstream, are not robot contact supervision.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from ..robots.constants import hand_joint_names
from .handedness import joint_order, require_side, resolve_hand_side, with_array_side
from .reference_dataset import ReferenceDataset, validate_episode


class GrabSourceDataset:
    """Lazy loader for MANO-decoded full sequences, preserving source units."""

    def __init__(self, manifest, expected_side=None):
        self.expected_side = expected_side
        self.manifest = Path(manifest).resolve()
        self.rows = json.loads(self.manifest.read_text())

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = self.manifest.parent / row["file"]
        with np.load(path, allow_pickle=False) as z:
            data = {name: z[name].copy() for name in z.files}
        metadata = with_array_side(row, data)
        side = resolve_hand_side(metadata)
        require_side(side, self.expected_side)
        data["hand_side"] = side
        n = len(data["timestamps_s"])
        for name, shape in [
            ("source_mano_joints_world_m", (n, 21, 3)),
            ("object_pos_world_m", (n, 3)),
            ("object_quat_wxyz", (n, 4)),
        ]:
            if data[name].shape != shape or not np.isfinite(data[name]).all():
                raise ValueError(f"{path}: invalid {name}")
        if (
            n < 2
            or not np.isfinite(data["timestamps_s"]).all()
            or not (np.diff(data["timestamps_s"]) > 0).all()
        ):
            raise ValueError(f"{path}: invalid timeline")
        if not np.allclose(np.linalg.norm(data["object_quat_wxyz"], axis=-1), 1, atol=0.01):
            raise ValueError(f"{path}: invalid object quaternion")
        return data


def load_grab(record):
    with np.load(record["reference"], allow_pickle=False) as z:
        side, order = joint_order(with_array_side(record, z), z["joint_names"].tolist())
        if z["joint_pos"].ndim != 2 or z["joint_pos"].shape[1] != 22:
            raise ValueError("Expected 22 GRAB joint columns")
        q = z["joint_pos"][:, order].copy()
        time = z["timestamps_s"].copy()
        root, quat = z["root_pos_w"].copy(), z["root_quat_wxyz"].copy()
        if not np.allclose(np.linalg.norm(quat, axis=-1), 1, atol=0.01):
            raise ValueError("GRAB retarget root quaternion must be unit wxyz")
        wrist = np.c_[
            root - np.asarray(record.get("palm_zero_joint_offset_m", [0.0, 0.0, 0.2])),
            np.unwrap(Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_euler("XYZ"), axis=0),
        ]
        return validate_episode(
            SimpleNamespace(
                source="grab",
                sequence=record["key"],
                hand_q=q,
                hand_ctrl_applied=q,
                wrist_ctrl=wrist,
                object_pos=z["object_pos_w"].copy(),
                object_quat=z["object_quat_wxyz"].copy(),
                time=time - time[0],
                object_present=True,
                hand_side=side,
                joint_names=tuple(hand_joint_names(side)),
            )
        )


class GrabDataset(ReferenceDataset):
    """Uses the shared padded-batch collator and complete reference sequences."""
