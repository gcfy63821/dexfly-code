"""Run DexX-Force training, distillation and held-out checks on one GPU."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "src/dexfly_training/configs"


def smoke_tasks(tasks, output):
    """Preserve train/eval membership and supply one teacher scene per student task."""
    output.mkdir()
    for name in ("student_dagger", "student_eval256"):
        rows = json.loads((tasks / f"{name}.json").read_text())[:32]
        if len(rows) != 32:
            raise ValueError(f"Smoke run needs 32 entries in {name}")
        training = name == "student_dagger"
        paths = [r["reference"] for r in rows]
        split = "train" if training else "eval"
        (output / f"teacher_{split}.json").write_text(json.dumps(paths))
        (output / f"{name}.json").write_text(json.dumps(rows))
        if training:
            (output / "student_train64.json").write_text(json.dumps(rows))


def compare_students(out):
    """Compare per-reference results only for matching resets and scene order."""
    paths = (out / "eval_dagger", out / "eval_retention")
    before, after = [
        json.loads((path / "first_episode_scoring_audit.json").read_text())
        for path in paths
    ]
    matched = [r["key"] for r in before] == [r["key"] for r in after] and all(
        (paths[0] / f).read_bytes() == (paths[1] / f).read_bytes()
        for f in ("references.json", "pregrasp_alignment.json", "resets.jsonl")
    )
    result = {"matching_resets": matched}
    for path, rows in zip(paths, (before, after), strict=True):
        result[path.name] = {
            "episodes": len(rows),
            **{
                k: sum(r[k] for r in rows)
                for k in (
                    "finite",
                    "lift_success",
                    "hold_1s_success",
                    "hold_5s_success",
                    "drop_after_lift",
                )
            },
            "episodes_over_20N": sum(r["peak_tip_force_N"] > 20 for r in rows),
        }
    if matched:
        for label, old in (("gained_hold5", False), ("lost_hold5", True)):
            result[label] = [
                a["key"]
                for a, b in zip(before, after, strict=True)
                if a["hold_5s_success"] == old and b["hold_5s_success"] != old
            ]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--student-init",
        type=Path,
        help="Optional warm start. Default is a fresh H8x129 student.",
    )
    p.add_argument(
        "--isaac-run", type=Path, help="Isaac Lab python.sh, otherwise current Python"
    )
    p.add_argument("--num-envs", type=int, default=8192)
    p.add_argument(
        "--teacher-recipe",
        choices=("default", "full"),
        default="default",
        help="Early tracking with grasp and lift rewards (default) or full rewards",
    )
    continuation = p.add_mutually_exclusive_group()
    continuation.add_argument(
        "--full-after", type=int, nargs="?", const=5000, metavar="UPDATES",
        help="Continue the default teacher with full rewards after N updates (default 5000), adding 1000 updates by default.",
    )
    continuation.add_argument(
        "--object-only-after",
        type=int,
        nargs="?",
        const=4000,
        metavar="UPDATES",
        help="Switch the default teacher to object-only rewards after N completed updates (default switch: 4000). Keeps the total budget.",
    )
    p.add_argument(
        "--teacher-only",
        action="store_true",
        help="Stop after the teacher checkpoint and runtime validation",
    )
    p.add_argument(
        "--iterations",
        type=int,
        help="Total PPO updates, including any resumed updates (default: 5000, --full-after N: N + 1000, standalone full: 12200)",
    )
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--updates", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--trained-teacher",
        type=Path,
        help="Skip teacher training and use this completed checkpoint",
    )
    source.add_argument(
        "--resume-teacher", type=Path, help="Continue to --iterations total updates"
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="32 scenes, 2 teacher updates, 5 sweeps, 2 retention updates",
    )
    p.add_argument(
        "--unbounded-teacher-std",
        action="store_true",
        help="Reproduce the original run with unconstrained learned action noise.",
    )
    p.add_argument(
        "--current-contacts-only",
        action="store_true",
        help="Skip unused physics substep sensor histories in teacher training",
    )
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    use_default = a.teacher_recipe == "default"
    switch = a.full_after if a.full_after is not None else a.object_only_after
    if a.unbounded_teacher_std and (
        not use_default or a.trained_teacher or switch is not None
    ):
        p.error("--unbounded-teacher-std is for the original default teacher only")
    if a.teacher_only and a.trained_teacher:
        p.error("--trained-teacher skips the stage selected by --teacher-only")
    if a.iterations is None:
        a.iterations = 5000 if use_default else 12200
        if a.full_after is not None:
            a.iterations = a.full_after + 1000
    tasks, out = a.tasks.resolve(), a.output.resolve()
    if a.smoke and a.resume_teacher:
        p.error("--smoke starts a new teacher or uses --trained-teacher")
    if a.smoke:
        a.num_envs, a.iterations, a.episodes, a.updates = 32, 2, 5, 2
    if min(a.num_envs, a.iterations, a.episodes, a.updates) < 1:
        p.error("All run lengths and environment counts must be positive")
    if switch is not None:
        if not use_default or a.trained_teacher:
            p.error("A reward switch requires training the default teacher")
        if not 0 < switch < a.iterations:
            p.error(
                "Switch after at least one update and before the total budget. For --smoke switch after 1 update."
            )
    completed = 0
    if a.resume_teacher:
        import torch

        previous = torch.load(a.resume_teacher, map_location="cpu", weights_only=False)
        completed = int(previous["iter"]) + 1
        if completed >= a.iterations:
            p.error("Specify a target larger than the completed update count")
    if not a.dry_run:
        out.mkdir(parents=True)
    if a.smoke:
        if not a.dry_run:
            smoke_tasks(tasks, out / "smoke_tasks")
        tasks = out / "smoke_tasks"
    python = ["bash", str(a.isaac_run.resolve())] if a.isaac_run else [sys.executable]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")])
    env["PYTHONUNBUFFERED"] = "1"

    def run(name, script, result, *arguments):
        command = [
            *python,
            str(ROOT / "training/scripts" / (script + ".py")),
            *map(str, arguments),
            "--output",
            str(out / name),
            "--headless",
        ]
        print(name, json.dumps(command), flush=True)
        if a.dry_run:
            return
        with (out / (name + ".log")).open("x") as log:
            subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=ROOT,
                check=True,
            )
        if not (out / name / result).is_file():
            raise RuntimeError(f"Missing {result}, see {out}/{name}.log")

    def train_stage(name, config, start, stop, checkpoint):
        # The saved RSL-RL index is one less than the completed update count.
        run(
            name,
            "train_teacher",
            "runtime_validation.json",
            "--config",
            TRAINING / config,
            "--settings",
            TRAINING / "robot.json",
            "--sequences",
            tasks / "teacher_train.json",
            "--num-envs",
            a.num_envs,
            "--seed",
            a.seed,
            "--iterations",
            stop - start,
            *(["--resume", checkpoint.resolve()] if checkpoint else []),
            *(["--smoke"] if a.smoke else []),
            *(["--current-contacts-only"] if config != "full.yaml" or a.current_contacts_only else []),
            *(["--unbounded-teacher-std"] if a.unbounded_teacher_std else []),
        )
        result = out / name / f"model_{stop - 1}.pt"
        if not a.dry_run and not result.is_file():
            raise RuntimeError(f"Missing final teacher checkpoint {result}")
        return result

    if a.trained_teacher:
        teacher = a.trained_teacher.resolve()
    else:
        checkpoint = a.resume_teacher
        config = "teacher.yaml" if use_default else "full.yaml"
        if switch is not None:
            if completed < switch:
                checkpoint = train_stage(
                    "teacher_initial", config, completed, switch, checkpoint
                )
                completed = switch
            config = "full.yaml" if a.full_after is not None else "object_only.yaml"
        teacher = train_stage("teacher", config, completed, a.iterations, checkpoint)
    if a.teacher_only:
        return
    run(
        "dagger",
        "distill_student",
        "complete.json",
        "--teacher",
        teacher,
        "--grasp-curriculum",
        *(["--student-init", a.student_init.resolve()] if a.student_init else []),
        "--manifest",
        tasks / "student_dagger.json",
        "--seed",
        a.seed,
        "--episodes",
        a.episodes,
        "--replay-path",
        out / "replay.pt",
        "--approach-lift-m",
        0.08,
    )
    distilled = out / "dagger" / f"episode_{a.episodes:03d}/final/student.pt"
    run(
        "retention",
        "train_joint_prompt",
        "complete.json",
        "--teacher",
        teacher,
        "--student",
        distilled,
        "--seed",
        a.seed,
        "--manifest",
        tasks / "student_train64.json",
        "--updates",
        a.updates,
        "--common-step-offset",
        48000,
        "--critic-warmup",
        min(5, a.updates - 1),
    )
    final = out / "retention" / f"update_{a.updates:04d}/student.pt"
    for phase, actor in [("eval_dagger", distilled), ("eval_retention", final)]:
        run(
            phase,
            "train_joint_prompt",
            "complete.json",
            "--teacher",
            teacher,
            "--student",
            actor,
            "--seed",
            1001,
            "--manifest",
            tasks / "student_eval256.json",
            "--evaluate",
        )
    run(
        "eval_teacher",
        "evaluate_teacher",
        "summary.json",
        "--checkpoint",
        teacher,
        "--sequences",
        tasks / "teacher_eval.json",
        "--patterns",
        "full_joint",
        "--evaluation-seed",
        1001,
        "--no-training-spatial-augmentation",
        "--support-surface",
        "--robot-usd",
        ROOT / "assets/right_sharpa_floating_vendor_filters.usd",
    )
    if not a.dry_run:
        results = {
            name: json.loads((out / name / "complete.json").read_text())
            for name in ("dagger", "retention", "eval_dagger", "eval_retention")
        }
        results["student_comparison"] = compare_students(out)
        results["eval_teacher"] = json.loads(
            (out / "eval_teacher/summary.json").read_text()
        )
        (out / "complete.json").write_text(
            json.dumps(dict(teacher=str(teacher), smoke=a.smoke, **results), indent=2)
        )


if __name__ == "__main__":
    main()
