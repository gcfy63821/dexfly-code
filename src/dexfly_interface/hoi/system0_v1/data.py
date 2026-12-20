"""Source-grouped splits and fixed-scene source/task-balanced allocation."""

import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dexfly_interface.hoi.data.mixed_reference import load_reference
from dexfly_interface.hoi.data.reference_dataset import read_descriptor


def source_group(record):
    if record.get("source_sequence_id"):
        return "human:" + record["source_sequence_id"]
    key = record["key"]
    key = re.sub(r"#segment\d+$|_segment\d+$", "", key)
    if "/" in key:
        source, sequence = key.split("/", 1)
        source = "dexycb" if source.startswith("dexycb") else source
        return source + ":" + sequence
    return record["kind"] + ":" + key


def task_family(record, episode):
    if not episode.object_present:
        return "free_hand"
    wrist_q = Rotation.from_euler("XYZ", episode.wrist_ctrl[:, 3:])
    palm = episode.wrist_ctrl[:, :3] + np.array([0.0, 0.0, 0.2])
    relative_xyz = wrist_q.inv().apply(episode.object_pos - palm)
    object_rotation = Rotation.from_quat(episode.object_quat[:, [1, 2, 3, 0]])
    relative_rotation = wrist_q.inv() * object_rotation
    translation = np.linalg.norm(relative_xyz - relative_xyz[:1], axis=-1).max()
    rotation = (relative_rotation[0].inv() * relative_rotation).magnitude().max()
    if translation < 0.02 and rotation < 0.15:
        return "hold_candidate"
    if translation < 0.05 and rotation > 0.35:
        return "rotation_candidate"
    if translation > 0.03 and rotation < 0.35:
        return "translation_candidate"
    return "hoi_tracking"


def prepare_descriptors(paths, output, seed=42):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for index, path in enumerate(paths):
        record = json.loads(Path(path).read_text())
        episode = load_reference(path)
        record = dict(
            record,
            source_descriptor=str(Path(path).resolve()),
            source_group=source_group(record),
            task_family=task_family(record, episode),
            robot_model="sharpa_right",
            units={"position": "m", "angle": "rad", "time": "s"},
            timestamps_present=True,
            object_pose_available=bool(episode.object_present),
            contact_labels_required=False,
            physical_validation_status="unverified reference; not marked physical success",
        )
        if not np.isfinite(episode.hand_q).all() or not (np.diff(episode.time) > 0).all():
            raise ValueError(f"Invalid motion {path}")
        destination = output / f"{index:04}.json"
        destination.write_text(json.dumps(record, indent=2) + "\n")
        records.append((str(destination.resolve()), record))
    groups = sorted({r["source_group"] for _, r in records})
    random.Random(seed).shuffle(groups)
    train_n = max(1, int(0.8 * len(groups)))
    val_n = int(0.1 * len(groups))
    assignment = {
        group: "train" if i < train_n else "val" if i < train_n + val_n else "test"
        for i, group in enumerate(groups)
    }
    summary = {}
    for split in ["train", "val", "test"]:
        selected = [path for path, r in records if assignment[r["source_group"]] == split]
        (output / (split + ".json")).write_text(json.dumps(selected, indent=2) + "\n")
        summary[split] = len(selected)
    (output / "all.json").write_text(json.dumps([path for path, _ in records], indent=2) + "\n")
    (output / "summary.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "split_counts": summary,
                "source_groups": len(groups),
                "tasks": dict(Counter(r["task_family"] for _, r in records)),
                "note": "New V1 source-group split. Legacy teacher already saw all references; no claim of held-out legacy generalization.",
            },
            indent=2,
        )
        + "\n"
    )
    return summary


def allocate_fixed_scenes(paths, num_envs, seed=42):
    if num_envs < 1:
        raise ValueError("num_envs must be positive")
    records = [read_descriptor(p) for p in paths]
    keys = [
        (
            r["key"].split("/")[0],
            r.get("task_family", r.get("action_label", r["kind"])),
            r.get("object_model_id", ""),
        )
        for r in records
    ]
    counts = Counter(keys)
    weights = [1 / counts[k] for k in keys]
    rng = random.Random(seed)
    if num_envs < len(paths):
        # Weighted sampling without replacement chooses a bounded fixed-asset scene bank.
        import math

        scores = [math.log(max(rng.random(), 1e-300)) / w for w in weights]
        selected = sorted(range(len(paths)), key=lambda i: scores[i], reverse=True)[:num_envs]
        return [paths[i] for i in selected]
    extra = rng.choices(range(len(paths)), weights=weights, k=num_envs - len(paths))
    return list(paths) + [paths[i] for i in extra]


def resumed_curriculum_steps(previous, checkpoint_iteration, rollout_steps):
    """Continue the control-step curriculum from a saved PPO update."""
    origin = previous.get("initialization", "fresh PPO")
    start = 0 if origin == "fresh PPO" else int(Path(origin).stem.rsplit("_", 1)[-1])
    updates = checkpoint_iteration - start + 1
    if updates < 0:
        raise ValueError("Checkpoint precedes this training segment")
    return (
        previous.get("stage", {}).get("initialization_curriculum_offset_steps", 0)
        + updates * rollout_steps
    )
