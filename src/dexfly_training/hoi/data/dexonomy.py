"""Floating-wrist Sharpa + object references from Dexonomy retargeting.

These are kinematic grasp references, not object-free motion or executed actions.
"""

import numpy as np

from .dexcanvas import episode_from_arrays


def load_dexonomy(record):
    with np.load(record["reference"], allow_pickle=False) as archive:
        data = {
            key: archive[key]
            for key in ("timestamps_s", "joint_pos", "joint_names", "root_pos_w", "root_quat_wxyz")
        }
        obj = archive["object_pose"]
    n = len(data["timestamps_s"])
    if obj.shape != (n, 7):
        raise ValueError("Dexonomy object_pose must be (T, 7), xyz+wxyz")
    data["object_pos_w"], data["object_quat_wxyz"] = obj[:, :3], obj[:, 3:]
    # Availability only: this does not assert contact or physical success.
    data["object_valid"] = np.ones(n, dtype=bool)
    data["quality_fit_speed_mask"] = np.ones(n, dtype=bool)
    full = dict(record, frame_start=0, frame_end=n)
    return episode_from_arrays(full, data, "dexonomy")
