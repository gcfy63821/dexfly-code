"""Read published Sharpa HOI references and make teacher / RL64 task lists.

The published reference is a kinematic target, never a teacher action label.
Teacher actions for DAgger are queried online in the simulator.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

DEFAULT_ROOT = Path("/mnt/oss/datasets/hoi/dexonomy-sharpa/grasp1000-hand-only-v1-20261209")


def read_cleaned_manifest(root: Path = DEFAULT_ROOT) -> list[dict]:
    """Resolve the public manifest's relative paths against its mounted version root."""
    root = Path(root).resolve()
    rows = json.loads((root / "manifest.json").read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty list in the cleaned manifest")
    result = []
    for row in rows:
        resolved = dict(row)
        for field in ("reference", "object_usd", "object_visual"):
            relative = Path(row[field])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Invalid {field}: {relative}")
            resolved[field] = str(root / relative)
        result.append(resolved)
    return result


def descriptor(row: dict) -> dict:
    """Descriptor understood by the existing Dexonomy Isaac Lab loader."""
    return {
        "kind": "dexonomy",
        "key": row["key"],
        "hand_side": "right",
        "robot": "sharpa",
        "reference": row["reference"],
        "object_usd": row["object_usd"],
        "object_model_id": row["object_id"],
        "ground_height_m": 0.0,
        "mass_kg": 0.05,
        "source_group": row["key"],
        "status": "kinematic_reference_only",
    }


def student_row(row: dict, descriptor_path: Path) -> dict:
    """Use Dexonomy phase timing as a precontact *proxy*, not a force label."""
    with np.load(row["reference"], allow_pickle=False) as archive:
        phase = archive["phase"]
        q = archive["joint_pos"]
        time = archive["timestamps_s"]
        names = archive["joint_names"].tolist()
    if q.ndim != 2 or q.shape[1] != 22 or len(q) != len(phase) or len(time) != len(q):
        raise ValueError(f"Invalid reference dimensions: {row['reference']}")
    if not np.isfinite(q).all() or not np.isfinite(time).all():
        raise ValueError(f"Nonfinite reference: {row['reference']}")
    if not np.allclose(np.diff(time), 1 / 30, atol=1e-4):
        raise ValueError(f"Expected 30 Hz Dexonomy reference: {row['reference']}")
    closing = np.flatnonzero(phase == "CLOSE")
    if not len(closing) or closing[0] < 6 or closing[-1] + 30 >= len(q):
        raise ValueError(f"No usable CLOSE/LIFT/HOLD phase: {row['reference']}")
    onset = int(closing[0])
    return {
        "key": row["key"],
        "source": "dexonomy",
        "object_id": row["object_id"],
        "grasp_type": row["grasp_type"],
        "reference": str(descriptor_path),
        "rollout_mode": "precontact",
        "T_frame": onset,
        "contact_seconds": float(time[onset]),
        "contact_time_basis": "Dexonomy CLOSE phase onset; no measured contact",
        "switch_frame": onset - 5,
        "reference_control_steps": len(q),
        "anchor_frame": onset - 1,
        "anchor_path": row["reference"],
        "anchor_q": q[onset - 1].tolist(),
        "desired_frame": int(closing[-1]),
        "desired_path": row["reference"],
        "desired_q": q[closing[-1]].tolist(),
        "joint_names": names,
    }


def prepare(root: Path, output: Path, seed: int = 42, cache_root: Path | None = None) -> dict:
    """Write all teacher references and object-disjoint 64/256 student panels."""
    if output.exists():
        raise FileExistsError(output)
    published_root = Path(root).resolve()
    if cache_root is not None:
        if cache_root.exists():
            raise FileExistsError(cache_root)
        shutil.copytree(published_root, cache_root)
        root = cache_root
    cleaned = read_cleaned_manifest(root)
    output.mkdir(parents=True)
    descriptor_dir = output / "descriptors"
    descriptor_dir.mkdir()
    teacher_paths: list[str] = []
    descriptor_paths: list[Path] = []
    for index, row in enumerate(cleaned):
        path = descriptor_dir / f"{index:05d}.json"
        path.write_text(json.dumps(descriptor(row), indent=2) + "\n")
        teacher_paths.append(str(path))
        descriptor_paths.append(path)
    # Split by object identity; the teacher is trained on all references, so its
    # historical exposure is separate from this student-level split.
    objects = np.array(sorted({row["object_id"] for row in cleaned}))
    rng = np.random.default_rng(seed)
    rng.shuffle(objects)
    eval_objects = set(objects[: max(64, len(objects) // 5)])
    train_candidates = [i for i, row in enumerate(cleaned) if row["object_id"] not in eval_objects]
    eval_candidates = [i for i, row in enumerate(cleaned) if row["object_id"] in eval_objects]
    train_indices = rng.choice(len(train_candidates), 64, replace=False)
    eval_indices = rng.choice(len(eval_candidates), 256, replace=False)
    train = [
        student_row(cleaned[train_candidates[int(i)]], descriptor_paths[train_candidates[int(i)]])
        for i in train_indices
    ]
    evaluation = [
        student_row(cleaned[eval_candidates[int(i)]], descriptor_paths[eval_candidates[int(i)]])
        for i in eval_indices
    ]
    for name, rows in [
        ("teacher_train", teacher_paths),
        ("teacher_smoke4", teacher_paths[:4]),
        ("student_train64", train),
        ("student_eval256", evaluation),
        ("student_smoke4", train[:4]),
    ]:
        (output / f"{name}.json").write_text(json.dumps(rows, indent=2) + "\n")
    summary = {
        "cleaned_root": str(Path(root).resolve()),
        "published_source_root": str(published_root),
        "teacher_references": len(teacher_paths),
        "teacher_objects": len(objects),
        "student_train_references": len(train),
        "student_train_objects": len({row["object_id"] for row in train}),
        "student_eval_references": len(evaluation),
        "student_eval_objects": len({row["object_id"] for row in evaluation}),
        "student_split_seed": seed,
        "student_timing": (
            "Dexonomy CLOSE phase onset minus five control frames; not measured contact"
        ),
        "teacher_eval_object_exposure": (
            "possible; verify actual scene allocation after teacher training"
        ),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleaned-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cache-root",
        type=Path,
        help="Copy the published cleaned version to CPFS for a DSW without OSS mount",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(prepare(args.cleaned_root, args.output, args.seed, args.cache_root), indent=2))


if __name__ == "__main__":
    main()
