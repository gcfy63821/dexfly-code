"""DexCanvas Sharpa references: preserve native time and continuous valid windows."""

from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from ..robots.constants import hand_joint_names
from .handedness import joint_order, with_array_side


def continuous_windows(mask, time, min_frames=8, min_duration_s=0.25, max_gap_factor=3.0):
    mask = np.asarray(mask, dtype=bool)
    time = np.asarray(time)
    if (
        len(mask) != len(time)
        or len(time) < 2
        or not np.isfinite(time).all()
        or not (np.diff(time) > 0).all()
    ):
        raise ValueError("Invalid DexCanvas timeline")
    gaps = np.diff(time) > max_gap_factor * np.median(np.diff(time))
    starts = np.flatnonzero(mask & np.r_[True, ~mask[:-1] | gaps])
    ends = np.flatnonzero(mask & np.r_[~mask[1:] | gaps, True]) + 1
    return [
        (int(s), int(e))
        for s, e in zip(starts, ends, strict=False)
        if e - s >= min_frames and time[e - 1] - time[s] >= min_duration_s
    ]


def valid_frames(data):
    time = np.asarray(data["timestamps_s"])
    n = len(time)
    mask = np.asarray(data["quality_fit_speed_mask"], dtype=bool).copy()
    mask &= np.asarray(data["object_valid"], dtype=bool)
    for name in ["joint_pos", "root_pos_w", "root_quat_wxyz", "object_pos_w", "object_quat_wxyz"]:
        value = np.asarray(data[name])
        if len(value) != n:
            raise ValueError(f"{name}: inconsistent frame count")
        mask &= np.isfinite(value).reshape(n, -1).all(-1)
    for name in ["root_quat_wxyz", "object_quat_wxyz"]:
        mask &= np.abs(np.linalg.norm(data[name], axis=-1) - 1) < 0.01
    return mask


def load_dexcanvas(record):
    with np.load(record["reference"], allow_pickle=False) as archive:
        fields = (
            "timestamps_s",
            "quality_fit_speed_mask",
            "object_valid",
            "joint_pos",
            "joint_names",
            "root_pos_w",
            "root_quat_wxyz",
            "object_pos_w",
            "object_quat_wxyz",
        )
        data = {name: archive[name] for name in fields}
        if "hand_side" in archive:
            data["hand_side"] = archive["hand_side"]
    return episode_from_arrays(record, data, "dexcanvas")


def episode_from_arrays(record, data, source):
    start, end = record["frame_start"], record["frame_end"]
    time = np.asarray(data["timestamps_s"])[start:end].copy()
    if len(time) < 2 or not valid_frames(data)[start:end].all():
        raise ValueError(f"{source} window contains invalid frames")
    if continuous_windows(np.ones(len(time), bool), time, min_frames=2, min_duration_s=0) != [
        (0, len(time))
    ]:
        raise ValueError(f"{source} window crosses timestamp gap")
    side, order = joint_order(with_array_side(record, data), data["joint_names"].tolist())
    if data["joint_pos"].ndim != 2 or data["joint_pos"].shape[1] != 22:
        raise ValueError(f"{source}: expected 22 joint columns")
    q = np.asarray(data["joint_pos"])[start:end, order].copy()
    root = np.asarray(data["root_pos_w"])[start:end]
    quat = np.asarray(data["root_quat_wxyz"])[start:end]
    # Floating-joint wrist translation differs from the palm link by a fixed world offset.
    wrist = np.c_[
        root - np.asarray(record.get("palm_zero_joint_offset_m", [0.0, 0.0, 0.2])),
        np.unwrap(Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_euler("XYZ"), axis=0),
    ]
    op = np.asarray(data["object_pos_w"])[start:end].copy()
    oq = np.asarray(data["object_quat_wxyz"])[start:end].copy()
    return SimpleNamespace(
        source=source,
        sequence=record["key"],
        hand_q=q,
        hand_ctrl_applied=q,
        wrist_ctrl=wrist,
        object_pos=op,
        object_quat=oq,
        time=time - time[0],
        object_present=True,
        hand_side=side,
        joint_names=tuple(hand_joint_names(side)),
    )


from .reference_dataset import ReferenceDataset, collate_references


class DexCanvasDataset(ReferenceDataset):
    """Compatibility name for the shared native reference dataset."""


collate_dexcanvas = collate_references
