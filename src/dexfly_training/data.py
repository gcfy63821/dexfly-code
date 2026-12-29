"""Read prepared hand-only references and make teacher / student task lists.

The published reference is a kinematic target, never a teacher action label.
Teacher actions for DAgger are queried online in the simulator.
"""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def read_cleaned_manifest(root: Path) -> list[dict]:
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


def student_row(row: dict, descriptor_path: Path, contact: dict | None = None) -> dict:
    """Use measured takeover if supplied, otherwise label CLOSE as a proxy."""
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
    end = float(time[-1] - time[0])
    steps = int(np.ceil(end / (1 / 30))) + 1
    grid = np.minimum(np.arange(steps) / 30, end)
    seconds = (
        float(contact["contact_seconds"])
        if contact
        else float(time[closing[0]] - time[0])
    )
    onset = int(np.argmin(np.abs(grid - seconds)))
    if not np.isfinite(seconds) or seconds > end + 1 / 30 or onset <= 5:
        raise ValueError(f"Invalid precontact clock for {row['key']}")
    anchor = int(closing[-1])
    return {
        "key": row["key"],
        "source": "dexonomy",
        "object_id": row["object_id"],
        "grasp_type": row["grasp_type"],
        "reference": str(descriptor_path),
        "rollout_mode": "precontact",
        "T_frame": onset,
        "contact_seconds": seconds,
        "contact_episode": contact["episode_id"] if contact else None,
        "contact_record_frame": contact["contact_record_frame"] if contact else None,
        "contact_time_basis": (
            "DexX-Force object force >0.5 N, relative timestamps_s"
            if contact
            else "Dexonomy CLOSE phase onset; no measured contact"
        ),
        "switch_frame": onset - 5,
        "reference_control_steps": steps,
        "anchor_frame": anchor,
        "anchor_path": row["reference"],
        "anchor_q": q[anchor].tolist(),
        "desired_frame": int(closing[-1]),
        "desired_path": row["reference"],
        "desired_q": q[closing[-1]].tolist(),
        "joint_names": names,
    }


def prepare(
    root: Path,
    output: Path,
    seed: int = 42,
    cache_root: Path | None = None,
    contacts_file: Path | None = None,
    dagger_count: int = 2048,
) -> dict:
    """Split by object and select DAgger, PPO and evaluation references."""
    output = output.resolve()
    if dagger_count < 64:
        raise ValueError("DAgger must include at least 64 tasks for student PPO")
    contacts = json.loads(contacts_file.read_text()) if contacts_file else None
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

    def write_descriptor(item):
        index, row = item
        path = descriptor_dir / f"{index:05d}.json"
        path.write_text(json.dumps(descriptor(row), indent=2) + "\n")
        return path

    with ThreadPoolExecutor(8) as pool:
        descriptor_paths = list(pool.map(write_descriptor, enumerate(cleaned)))
    objects = np.array(sorted({row["object_id"] for row in cleaned}))
    rng = np.random.default_rng(seed)
    rng.shuffle(objects)
    eval_objects = set(objects[: max(64, len(objects) // 5)])
    eligible = [
        i
        for i, r in enumerate(cleaned)
        if contacts is None or r.get("source_reference_id") in contacts
    ]
    train_candidates = [
        i for i in eligible if cleaned[i]["object_id"] not in eval_objects
    ]
    eval_candidates = [i for i in eligible if cleaned[i]["object_id"] in eval_objects]
    if len(train_candidates) < dagger_count or len(eval_candidates) < 256:
        raise ValueError(
            f"Insufficient eligible tasks: {len(train_candidates)} train, "
            f"{len(eval_candidates)} eval"
        )

    def read_student(i):
        row = cleaned[i]
        contact = contacts[row["source_reference_id"]] if contacts is not None else None
        return student_row(row, descriptor_paths[i], contact)

    with ThreadPoolExecutor(8) as pool:
        train = list(
            pool.map(
                read_student, rng.choice(train_candidates, dagger_count, replace=False)
            )
        )
        evaluation = list(
            pool.map(read_student, rng.choice(eval_candidates, 256, replace=False))
        )
    teacher_paths = [
        str(path)
        for path, r in zip(descriptor_paths, cleaned)
        if r["object_id"] not in eval_objects
    ]
    for name, rows in [
        ("teacher_train", teacher_paths),
        ("teacher_smoke4", teacher_paths[:4]),
        ("teacher_eval", [r["reference"] for r in evaluation]),
        ("student_dagger", train),
        ("student_train64", train[:64]),
        ("student_eval256", evaluation),
        ("student_smoke4", train[:4]),
    ]:
        (output / f"{name}.json").write_text(json.dumps(rows, indent=2) + "\n")
    summary = {
        "cleaned_root": str(Path(root).resolve()),
        "published_source_root": str(published_root),
        "teacher_references": len(teacher_paths),
        "teacher_objects": len(objects) - len(eval_objects),
        "all_references": len(cleaned),
        "eligible_student_references": len(eligible),
        "contacts": str(contacts_file) if contacts_file else None,
        "student_train_references": len(train),
        "student_train_objects": len({row["object_id"] for row in train}),
        "student_eval_references": len(evaluation),
        "student_eval_objects": len({row["object_id"] for row in evaluation}),
        "student_split_seed": seed,
        "student_timing": (
            "Measured object-force contact minus five frames"
            if contacts is not None
            else "Dexonomy CLOSE phase onset minus five control frames; not measured contact"
        ),
        "teacher_eval_object_exposure": (
            "excluded by object_id in this preparation; prior model exposure unknown"
        ),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset-dir", type=Path, help="DexX-Force root with prepared USDs")
    source.add_argument("--cleaned-root", type=Path, help="Already converted hand-only data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cache-root",
        type=Path,
        help="Copy the prepared dataset to another local path before creating task lists",
    )
    parser.add_argument("--contacts", type=Path)
    parser.add_argument("--dagger-count", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.dataset_dir:
        from .convert_dexx_force import convert
        from .force_contacts import extract

        if args.cache_root or args.contacts:
            parser.error("--cache-root and --contacts apply to --cleaned-root only")
        args.output.mkdir(parents=True, exist_ok=False)
        args.cleaned_root = args.output / "hand"
        args.contacts = args.output / "contacts.json"
        convert(args.dataset_dir, args.cleaned_root)
        extract(args.dataset_dir, args.contacts)
        args.output = args.output / "tasks"
    print(
        json.dumps(
            prepare(
                args.cleaned_root,
                args.output,
                args.seed,
                args.cache_root,
                args.contacts,
                args.dagger_count,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
