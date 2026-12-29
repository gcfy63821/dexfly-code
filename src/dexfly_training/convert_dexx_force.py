"""Convert the public DexX-Force Dexonomy shards and prepared geometry to free-hand tasks."""

import argparse
import io
import json
import shutil
from pathlib import Path

import numpy as np

from .dexx_force_reader import Dataset

REQUIRED = (
    "joint_pos",
    "joint_vel",
    "joint_names",
    "root_pos_w",
    "root_quat_wxyz",
    "object_pose",
    "phase",
    "timestamps_s",
)


def convert(
    source_root: Path, output: Path, limit: int = 0, copy_assets: bool = False
) -> dict:
    source_root, output = source_root.resolve(), output.resolve()
    if limit < 0:
        raise ValueError("Expected a nonnegative reference limit")
    output.mkdir(parents=True, exist_ok=False)
    result = []
    seen = set()
    with Dataset(source_root) as dataset:
        for row in dataset.rows("dexonomy"):
            if limit and len(result) >= limit:
                break
            ref_id = row["reference_id"]
            if ref_id in seen:
                continue
            # Use the original hand reference, before the arm's world-frame alignment.
            meta = json.loads(dataset.read_bytes(row["reference_metadata"]))
            obj = row["object_id"]
            case = meta["source_case_id"]
            trial = int(meta["placement_trial"])
            name = f"{case}_placement{trial}"
            if (
                ref_id != f"dxn/{obj}/{name}"
                or row["asset_id"] != f"dexonomy/{obj}/{case}"
            ):
                raise ValueError(
                    f"Inconsistent Dexonomy reference and geometry for {ref_id}"
                )
            asset = {}
            for field, source_field in (
                ("object_usd", "object_asset"),
                ("object_visual", "visual_mesh"),
            ):
                relative = Path(row[source_field])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(
                        f"Expected a dataset-relative asset path: {relative}"
                    )
                source = source_root / relative
                if not source.is_file():
                    raise FileNotFoundError(
                        f"{source} missing. Run DexX-Force prepare_assets.py --usd --all first."
                    )
                target = output / relative
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if copy_assets:
                        shutil.copy2(source, target)
                    else:
                        target.symlink_to(source)
                asset[field] = relative.as_posix()

            member = meta["preserved_references"]["retargeted_sharpa_reference"]
            payload = dataset.read_bytes(member)
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                if not set(REQUIRED).issubset(archive.files):
                    raise ValueError(f"Missing pure-hand reference arrays: {ref_id}")
                q = archive["joint_pos"]
                if q.ndim != 2 or q.shape[1] != 22 or not np.isfinite(q).all():
                    raise ValueError(f"Invalid 22-DoF hand reference: {ref_id}")
                if len(archive["timestamps_s"]) != len(q) or len(
                    archive["phase"]
                ) != len(q):
                    raise ValueError(f"Reference clock mismatch: {ref_id}")
            reference = Path("references") / f"{len(result):05d}.npz"
            target = output / reference
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            result.append(
                {
                    **asset,
                    "name": name,
                    "object_id": obj,
                    "case_id": case,
                    "trial": trial,
                    "key": f"dexonomy/{obj}/{name}",
                    "grasp_type": row["grasp_type"],
                    "frames": len(q),
                    "reference": reference.as_posix(),
                    "source_dataset": "DexX-Force",
                    "source_reference_id": ref_id,
                    "source_member": member,
                }
            )
            seen.add(ref_id)
    if not result:
        raise ValueError("No Dexonomy references found")
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    summary = {
        "references": len(result),
        "objects": len({r["object_id"] for r in result}),
        "hand": "right Sharpa 22 DoF, free wrist",
        "assets": "copied" if copy_assets else "linked",
        "source": str(source_root),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--copy-assets", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            convert(args.source_root, args.output, args.limit, args.copy_assets),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
