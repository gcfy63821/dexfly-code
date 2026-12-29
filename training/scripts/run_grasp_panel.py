"""Evaluate the 31 grasp tasks directly from DexX-Force."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--checkpoint", type=Path, default=repo / "checkpoints/teacher/model.pt"
)
source = parser.add_mutually_exclusive_group(required=True)
source.add_argument("--dataset-dir", type=Path, help="DexX-Force release root")
source.add_argument(
    "--manifest-root", type=Path, help="Existing prepared size/mode manifests"
)
parser.add_argument(
    "--asset-root", type=Path, help="Optional converted hand-only asset root"
)
parser.add_argument("--prepare-only", action="store_true")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--isaac-run", type=Path)
parser.add_argument(
    "--robot-usd",
    type=Path,
    default=repo / "assets/right_sharpa_floating_vendor_filters.usd",
)
parser.add_argument("--payload-grams", type=int, nargs="+", default=[250])
parser.add_argument("--evaluation-seed", type=int, default=1001)
parser.add_argument(
    "--sizes", nargs="+", choices=["small", "native", "large"], default=["native"]
)
parser.add_argument(
    "--modes",
    nargs="+",
    choices=["precontact", "legacy"],
    default=["precontact", "legacy"],
)
args = parser.parse_args()
if not args.prepare_only and not args.isaac_run:
    parser.error("Supply --isaac-run for simulation")
for key, value in vars(args).items():
    if isinstance(value, Path):
        setattr(args, key, value.resolve())
script = repo / "training/scripts/evaluate_grasp.py"
scales = {"small": 0.75, "native": 1.0, "large": 1.25}
args.output.mkdir(parents=True, exist_ok=True)
if args.dataset_dir:
    sys.path.insert(0, str(repo / "src"))
    from dexfly_training.grasp_panel import build_panel

    settings = json.loads(
        (args.checkpoint.parent / "params/hand_motion.json").read_text()
    )
    build_panel(
        args.dataset_dir,
        args.output / "inputs",
        repo / "data/grasp31.json",
        settings["joint_names"],
        {k: scales[k] for k in args.sizes},
        args.modes,
        args.asset_root,
    )
environment = os.environ.copy()
environment["PYTHONPATH"] = (
    str(repo / "src") + os.pathsep + environment.get("PYTHONPATH", "")
)
for size in args.sizes:
    for mode in args.modes:
        manifest_group = "filtered_native" if size == "native" else f"scaled_xyz_{size}"
        manifest = (
            (args.output / "inputs" / size)
            if args.dataset_dir
            else (args.manifest_root / manifest_group)
        ) / f"{mode}.json"
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        if args.prepare_only:
            print(manifest)
            continue
        name = f"{size}_{mode}"
        output = args.output / name
        command = [
            "bash",
            str(args.isaac_run),
            str(script),
            "--checkpoint",
            str(args.checkpoint),
            "--robot-usd",
            str(args.robot_usd),
            "--manifest",
            str(manifest),
            "--output",
            str(output),
            "--scale",
            str(scales[size]),
            "--payload-grams",
            *map(str, args.payload_grams),
            "--evaluation-seed",
            str(args.evaluation_seed),
            "--approach-lift-m",
            "0.08",
            "--timing-audit",
            "--headless",
        ]
        (args.output / f"{name}.command.json").write_text(
            json.dumps(command, indent=2) + "\n"
        )
        with (args.output / f"{name}.log").open("a") as log:
            result = subprocess.run(
                command,
                check=False,
                cwd=repo,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if result.returncode:
            raise SystemExit(
                f"{name} failed with exit code {result.returncode}; see {name}.log"
            )
        if not all(
            (output / f"{grams}g/episodes.json").is_file()
            for grams in args.payload_grams
        ):
            raise SystemExit(
                f"{name} ended before all masses were saved; see {name}.log"
            )
        print(f"Completed {name}", flush=True)

if args.prepare_only:
    raise SystemExit(0)

episodes = []
for size in args.sizes:
    for mode in args.modes:
        for grams in args.payload_grams:
            path = args.output / f"{size}_{mode}" / f"{grams}g" / "episodes.json"
            episodes.extend(json.loads(path.read_text()))
(args.output / "per_episode.json").write_text(json.dumps(episodes, indent=2) + "\n")
summary = {}
for row in episodes:
    key = (row["scale"], row["mass_g"])
    counts = summary.setdefault(
        key,
        {
            "scale": key[0],
            "mass_g": key[1],
            "tasks": 0,
            "lift_successes": 0,
            "sustained_lift_successes": 0,
            "hold5_successes": 0,
        },
    )
    counts["tasks"] += 1
    counts["lift_successes"] += row["lift_success"]
    counts["sustained_lift_successes"] += row["sustained_lift_success"]
    counts["hold5_successes"] += row["hold_5s_success"]
(args.output / "summary.json").write_text(
    json.dumps(list(summary.values()), indent=2) + "\n"
)
print(
    f"Total: lift {sum(row['lift_success'] for row in episodes)}/{len(episodes)}, "
    f"HOLD5 {sum(row['hold_5s_success'] for row in episodes)}/{len(episodes)}"
)
