"""Extract pure right Sharpa Dexonomy references from DexX-Force context shards.

The paired ``retargeted_sharpa_reference`` is used deliberately: the later
``heading_aligned_sharpa_reference`` changes world wrist/object frames.
Object USD assets are resolved from a matching prepared Dexonomy asset version.
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
from pathlib import Path

import numpy as np

from .dexx_force_reader import Dataset

REQUIRED = ("joint_pos", "joint_vel", "joint_names", "root_pos_w",
            "root_quat_wxyz", "object_pose", "phase", "timestamps_s")


def convert(source_root: Path, cleaned_root: Path, output: Path, limit: int = 0,
            copy_assets: bool = False) -> dict:
    source_root, cleaned_root, output = map(Path, (source_root, cleaned_root, output))
    if output.exists():
        raise FileExistsError(output)
    cleaned_rows = json.loads((cleaned_root / "manifest.json").read_text())
    assets = {(r["object_id"], r["case_id"], int(r["trial"])): r for r in cleaned_rows}
    output.mkdir(parents=True)
    object_link = output / "objects"
    if not copy_assets:
        object_link.symlink_to((cleaned_root / "objects").resolve(), target_is_directory=True)
    result = []
    seen = set()
    with Dataset(source_root) as dataset:
        for row in dataset.rows("dexonomy"):
            if limit and len(result) >= limit:
                break
            metadata, _ = dataset.reference(row, fields=["phase"])
            key = (row["object_id"], metadata["source_case_id"], int(metadata["placement_trial"]))
            if key in seen:
                continue
            if key not in assets:
                raise KeyError(f"No matching cleaned object asset for {key}")
            asset = assets[key]
            member = metadata["preserved_references"]["retargeted_sharpa_reference"]
            with np.load(io.BytesIO(dataset.read_bytes(member)), allow_pickle=False) as archive:
                if not set(REQUIRED).issubset(archive.files):
                    raise ValueError(f"Missing pure-hand reference arrays: {row['reference_id']}")
                arrays = {name: archive[name] for name in archive.files}
            q = arrays["joint_pos"]
            if q.ndim != 2 or q.shape[1] != 22 or not np.isfinite(q).all():
                raise ValueError(f"Invalid 22-DoF hand reference: {row['reference_id']}")
            if len(arrays["timestamps_s"]) != len(q) or len(arrays["phase"]) != len(q):
                raise ValueError(f"Reference clock mismatch: {row['reference_id']}")
            reference = Path(asset["reference"])
            target = output / reference
            target.parent.mkdir(parents=True, exist_ok=True)
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **arrays)
            target.write_bytes(buffer.getvalue())
            for field in ("object_usd", "object_visual"):
                if not (output / asset[field]).is_file():
                    if not copy_assets:
                        raise FileNotFoundError(output / asset[field])
                    source = cleaned_root / asset[field]
                    destination = output / asset[field]
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, destination)
            result.append({**asset, "reference": reference.as_posix(),
                           "source_dataset": "DexX-Force",
                           "source_reference_id": row["reference_id"],
                           "source_member": member})
            seen.add(key)
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    summary = {"references": len(result), "objects": len({r["object_id"] for r in result}),
               "hand": "right Sharpa 22 DoF, free wrist; no FR3 joints",
               "assets": "copied" if copy_assets else str(object_link.resolve()),
               "source": str(source_root), "cleaned_asset_root": str(cleaned_root)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--cleaned-asset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--copy-assets", action="store_true")
    args = parser.parse_args()
    print(json.dumps(convert(args.source_root, args.cleaned_asset_root, args.output,
                             args.limit, args.copy_assets), indent=2))


if __name__ == "__main__":
    main()
