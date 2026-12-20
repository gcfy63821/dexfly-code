"""Native side-aware DexterHand retarget loading, without automatic mirroring."""

from functools import lru_cache

import numpy as np

from .dexcanvas import DexCanvasDataset, collate_dexcanvas, episode_from_arrays


@lru_cache(maxsize=8)
def read_dexterhand_arrays(reference, quality):
    with np.load(reference, allow_pickle=False) as archive:
        fields = (
            "joint_pos",
            "joint_names",
            "root_pos_w",
            "root_quat_wxyz",
            "object_pos_w",
            "object_quat_wxyz",
            "object_valid",
            "sequence_starts",
            "source_frame_index",
            "fps",
        )
        data = {name: archive[name] for name in fields}
        if "hand_side" in archive:
            data["hand_side"] = archive["hand_side"]
    with np.load(quality, allow_pickle=False) as archive:
        data["quality_fit_speed_mask"] = archive["screening_mask"].copy()
    fps = float(data["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid DexterHand fps")
    data["timestamps_s"] = data["source_frame_index"].astype(np.float64) / fps
    for value in data.values():
        value.setflags(write=False)
    return data


def load_dexterhand(record):
    data = read_dexterhand_arrays(record["reference"], record["quality_reference"])
    start, end = record["frame_start"], record["frame_end"]
    if ((data["sequence_starts"] > start) & (data["sequence_starts"] < end)).any():
        raise ValueError("DexterHand window crosses source segment boundary")
    return episode_from_arrays(record, data, "dexterhand")


class DexterHandDataset(DexCanvasDataset):
    """Same padded batch fields as DexCanvas; compatible with ConcatDataset."""


collate_dexterhand = collate_dexcanvas
