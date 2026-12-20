"""Source-aware pregrasps; only initialization uses the source anchor."""

import numpy as np


def flexion_mask(names):
    return np.array([n.endswith(("_FE", "_PIP", "_DIP", "_IP")) for n in names])


def open_from_anchor(anchor, names, bounds, amount):
    if not 0.2 <= amount <= 0.8:
        raise ValueError("Opening amount must be in [0.2,0.8]")
    q = np.asarray(anchor, dtype=float).clip(bounds[:, 0], bounds[:, 1])
    natural = np.zeros_like(q).clip(bounds[:, 0], bounds[:, 1])
    mask = flexion_mask(names)
    # Never bend an already extended joint toward zero in the name of opening.
    q[mask] -= amount * np.maximum(q[mask] - natural[mask], 0.0)
    return q


def choose(rows, names, bounds, fixed, seed):
    rng = np.random.default_rng(seed)
    poses = []
    events = []
    for row in rows:
        dynamic = row["source"] == "dexonomy" or rng.random() < 0.5
        if dynamic:
            amount = float(rng.uniform(0.2, 0.8))
            q = open_from_anchor(row["anchor_q"], names, bounds, amount)
            event = dict(
                mode="dexonomy_grasp_open"
                if row["source"] == "dexonomy"
                else (
                    "hoi_reference_open"
                    if row.get("target_origin") == "reference_fallback"
                    else "hoi_contact_open"
                ),
                opening_fraction=amount,
                anchor_frame=row["anchor_frame"],
                anchor_path=row["anchor_path"],
                grasp_type=row.get("grasp_type"),
            )
        else:
            index = int(rng.integers(len(fixed)))
            q = np.asarray(fixed[index]).copy()
            event = dict(mode="hoi_fixed", fixed_index=index)
        poses.append(q)
        events.append(dict(key=row["key"], **event))
    return np.asarray(poses), events
