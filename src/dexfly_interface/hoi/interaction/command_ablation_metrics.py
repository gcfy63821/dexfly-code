"""Physical task scoring for paired command ablations; no class-dependent criteria."""

import math

import numpy as np


def eval_cases():
    cases = [dict(kind="nominal", translation=[0.0, 0.0, 0.0], yaw=0.0)]
    rng = np.random.default_rng(42)
    for _ in range(5):
        angle = rng.uniform(-math.pi, math.pi)
        radius = rng.uniform(0.02, 0.05)
        cases.append(
            dict(
                kind="global",
                translation=[float(radius * np.cos(angle)), float(radius * np.sin(angle)), 0.0],
                yaw=float(rng.choice([-1, 1]) * rng.uniform(math.radians(10), math.radians(20))),
            )
        )
    for _ in range(5):
        cases.append(
            dict(
                kind="relative",
                translation=[*rng.uniform(-0.005, 0.005, 2).tolist(), 0.0],
                yaw=float(rng.uniform(-math.radians(5), math.radians(5))),
            )
        )
    return cases


def first_run(mask, steps):
    if len(mask) < steps:
        return None
    hits = np.flatnonzero(
        np.convolve(np.asarray(mask, dtype=np.int32), np.ones(steps, dtype=np.int32), "valid")
        == steps
    )
    return int(hits[0] + steps - 1) if len(hits) else None


def score_episode(data, dt, hold_start, release_start):
    z = np.asarray(data["object_pose"])[:, 2] - data["initial_z"]
    contacts = np.asarray(data["object_contact_N"])
    force = np.linalg.norm(data["tip_force_N"], axis=-1)
    retained = (z >= 0.02) & ((contacts >= 0.5).sum(-1) >= 2)
    lift_at = first_run(retained[:release_start], math.ceil(0.5 / dt))
    dropped = (
        lift_at is not None
        and first_run(z[lift_at:release_start] < 0.01, math.ceil(0.2 / dt)) is not None
    )
    stable = {}
    for seconds in (1, 5):
        end = hold_start + round(seconds / dt)
        mask = retained[hold_start:end]
        complete = end <= release_start and end <= len(z)
        no_drop = first_run(z[hold_start:end] < 0.01, math.ceil(0.2 / dt)) is None
        stable[f"hold_{seconds}s_success"] = bool(
            complete and len(mask) and mask.mean() >= 0.95 and no_drop
        )
    finite = all(
        np.isfinite(data[k]).all()
        for k in ("object_pose", "hand_q", "tip_force_N", "object_contact_N")
    )
    if not finite:
        stable = {k: False for k in stable}
    return dict(
        lift_success=bool(lift_at is not None and finite),
        lift_time_s=lift_at * dt if lift_at is not None else None,
        drop_after_lift=bool(dropped),
        **stable,
        force_over_20N_fraction=float((force[:release_start] > 20).mean()),
        peak_tip_force_N=float(force[:release_start].max()),
        max_lift_m=float(z[:release_start].max()),
        finite=finite,
    )
