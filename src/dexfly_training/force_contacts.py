"""Recover takeover clocks from DexX-Force arm rollouts for hand-only DAgger."""

import argparse
import json
from pathlib import Path

import numpy as np

from .dexx_force_reader import Dataset


def first_contact(force, timestamps):
    hits = np.flatnonzero((np.linalg.norm(force, axis=-1) > 0.5).any(-1))
    if not len(hits):
        return None
    frame = int(hits[0])
    seconds = float(timestamps[frame] - timestamps[0])
    if not np.isfinite(seconds) or round(seconds * 30) <= 5:
        return None
    return {"contact_record_frame": frame, "contact_seconds": seconds}


def extract(root, output):
    # Keep the first eligible execution in archive order for each reference.
    contacts = {}
    with Dataset(root) as dataset:
        for row in dataset.rows("dexonomy"):
            ref = row["reference_id"]
            if ref in contacts:
                continue
            arrays = dataset.rollout(
                row, fields=["timestamps_s", "tactile_object_force_w"]
            )
            hit = first_contact(
                arrays["tactile_object_force_w"], arrays["timestamps_s"]
            )
            if hit:
                contacts[ref] = dict(**hit, episode_id=row["episode_id"])
    with output.open("x") as stream:
        json.dump(contacts, stream, indent=2)
    print("Measured precontact references", len(contacts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extract(args.source_root, args.output)
