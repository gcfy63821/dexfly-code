"""CPU checks for the end-to-end DexX-Force recipe."""

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from dexfly_training.approach import height_offset
from dexfly_training.data import prepare
from dexfly_training.force_contacts import first_contact
from dexfly_training.student_recipe import student_stage

ROOT = Path(__file__).resolve().parents[1]


def test_full_teacher_actor_and_rewards():
    cfg = yaml.safe_load((ROOT / "src/dexfly_training/configs/full.yaml").read_text())
    original = json.loads(
        (ROOT / "checkpoints/teacher/params/hand_motion.json").read_text()
    )
    assert all(original["stage"]["tracking"].get(k) == v for k, v in cfg["tracking"].items())
    assert not cfg["tracking"].get("no_wrist_xyz")
    assert cfg["reward_mode"] == "standard"
    assert cfg["trajectory_slip"] and cfg["final_object_reward"]
    for key in (
        "force",
        "slip",
        "hand",
        "object_pose_fine",
        "object_progress",
        "retention",
        "goal_lift_hold",
        "object_position",
        "object_rotation",
    ):
        assert cfg[key + "_weight"] > 0
    stage = student_stage(original)
    assert stage["wrist_offset"]["curriculum_offset_steps"] == 3200
    assert stage["spatial_augmentation"]["curriculum_offset_steps"] == 35200
    assert "button_teacher" not in stage and "button_teacher" in original["stage"]


def test_contact_clock_and_approach():
    forces = np.zeros((12, 5, 3))
    times = 1.0 + np.arange(12) / 30
    forces[6, 0, 0] = 0.5
    assert first_contact(forces, times) is None
    forces[9, 2, 0] = 0.51
    assert first_contact(forces, times)["contact_record_frame"] == 9
    forces[0, 0, 2] = 1
    assert first_contact(forces, times) is None
    z = height_offset(torch.arange(6), torch.tensor(4), 0.08)
    torch.testing.assert_close(z[[0, 2, 4, 5]], torch.tensor([0.08, 0.04, 0.0, 0.0]))


def test_force_manifests(tmp_path):
    q = np.arange(60 * 22).reshape(60, 22)
    np.savez(
        tmp_path / "ref.npz",
        joint_pos=q,
        joint_names=np.arange(22),
        phase=np.where(np.arange(60) == 12, "CLOSE", "OTHER"),
        timestamps_s=np.arange(60) / 30,
    )
    rows = [
        {
            "reference": "ref.npz",
            "key": str(i),
            "object_id": str(i // 4),
            "source_reference_id": str(i),
            "grasp_type": "test",
            "object_usd": "test.usd",
            "object_visual": "test.obj",
        }
        for i in range(640)
    ]
    (tmp_path / "manifest.json").write_text(json.dumps(rows))
    contacts = {
        str(i): {
            "episode_id": str(i),
            "contact_record_frame": 20,
            "contact_seconds": 20 / 30,
        }
        for i in range(640)
    }
    contact_file = tmp_path / "contacts.json"
    contact_file.write_text(json.dumps(contacts))
    out = tmp_path / "tasks"
    prepare(tmp_path, out, contacts_file=contact_file, dagger_count=128)

    def get(k):
        return json.loads((out / (k + ".json")).read_text())

    train = get("student_dagger")
    assert len(train) == 128 and train[:64] == get("student_train64")
    assert len(get("student_eval256")) == 256
    assert set(get("teacher_train")).isdisjoint(get("teacher_eval"))
    assert {r["object_id"] for r in train}.isdisjoint(
        r["object_id"] for r in get("student_eval256")
    )
    assert train[0]["switch_frame"] == 15
    assert train[0]["anchor_q"] == train[0]["desired_q"] == q[12].tolist()


def test_release_student_init():
    from dexfly_interface.interface_student import InterfaceStudent
    from dexfly_training.init_student import initialize

    settings = json.loads(
        (ROOT / "src/dexfly_training/configs/robot.json").read_text()
    )
    before = torch.random.get_rng_state()
    saved = initialize(settings, 42)
    assert torch.equal(before, torch.random.get_rng_state())
    actor = InterfaceStudent("contact_establishment_q", 8)
    actor.load_state_dict(saved["student_state_dict"])
    actions = actor(torch.zeros(4, 8, 129))
    assert actions.shape == (4, 22) and torch.isfinite(actions).all()
    assert saved["metadata"]["num_grasps"] == 0


def test_grasp_curriculum():
    from types import SimpleNamespace

    from dexfly_training.hoi.control.spatial_augmentation import (
        spatial_curriculum_scale,
    )
    from dexfly_training.student_recipe import grasp_curriculum

    cfg = SimpleNamespace(
        wrist_offset_curriculum_start_steps=0,
        wrist_offset_curriculum_ramp_steps=32000,
        spatial_curriculum_start_steps=0,
        spatial_curriculum_ramp_steps=48000,
    )
    for index, step in enumerate([0, 730, 1320, 2048, 2720]):
        scales = grasp_curriculum(cfg, step, index / 4)
        assert abs(scales["wrist_offset_scale"] - (0.10 + 0.225 * index)) < 1e-6
        for key in ("wrist_offset", "spatial"):
            prefix = key + "_curriculum_"
            actual = spatial_curriculum_scale(
                step + getattr(cfg, prefix + "offset_steps"),
                0,
                getattr(cfg, prefix + "ramp_steps"),
            )
            assert actual == scales[key + "_scale"]
    assert scales == {"wrist_offset_scale": 1, "spatial_scale": 1}


def test_fresh_pipeline(tmp_path):
    import subprocess
    import sys

    args = [
        sys.executable,
        str(ROOT / "training/scripts/run_force.py"),
        "--tasks",
        str(tmp_path),
        "--output",
        str(tmp_path / "out"),
        "--dry-run",
    ]
    commands = subprocess.check_output(args, text=True).splitlines()
    assert [line.split()[0] for line in commands] == [
        "teacher",
        "dagger",
        "retention",
        "eval_dagger",
        "eval_retention",
        "eval_teacher",
    ]
    assert "--student-init" not in commands[1] and "--grasp-curriculum" in commands[1]
    teacher = str(tmp_path / "trained.pt")
    downstream = subprocess.check_output(
        [*args, "--trained-teacher", teacher], text=True
    )
    assert downstream.startswith("dagger ") and teacher in downstream


def test_smoke_selection(tmp_path):
    import runpy

    smoke = runpy.run_path(str(ROOT / "training/scripts/run_force.py"))["smoke_tasks"]
    for k in ("student_dagger", "student_eval256"):
        (tmp_path / f"{k}.json").write_text(
            json.dumps([{"reference": f"{k}-{i}"} for i in range(40)])
        )
    dst = tmp_path / "sample"
    smoke(tmp_path, dst)
    train = json.loads((dst / "teacher_train.json").read_text())
    test = json.loads((dst / "teacher_eval.json").read_text())
    assert len(train) == len(test) == 32 and set(train).isdisjoint(test)
    assert train == [
        r["reference"] for r in json.loads((dst / "student_train64.json").read_text())
    ]


def test_teacher_current_forces_preserves_actor_history():
    from types import SimpleNamespace

    from dexfly_training.contact_sampling import current_contacts_only

    scene = SimpleNamespace(
        grasp_link=SimpleNamespace(history_length=3, filter_prim_paths_expr=["object"]),
        tactile_index=SimpleNamespace(history_length=3),
        actor_tactile_index=SimpleNamespace(history_length=0),
        state_history=SimpleNamespace(history_length=8),
        grasp_library=None,
    )
    assert current_contacts_only(scene) == {"grasp_link": 3, "tactile_index": 3}
    assert scene.grasp_link.history_length == scene.tactile_index.history_length == 0
    assert scene.grasp_link.filter_prim_paths_expr == ["object"]
    assert scene.state_history.history_length == 8


def test_paired_hold_changes(tmp_path):
    import runpy

    compare = runpy.run_path(str(ROOT / "training/scripts/run_force.py"))[
        "compare_students"
    ]
    for phase in ("eval_dagger", "eval_retention"):
        dest = tmp_path / phase
        dest.mkdir()
        for f in ("references.json", "pregrasp_alignment.json", "resets.jsonl"):
            (dest / f).write_text("[]")
        rows = [
            {
                "key": key,
                "finite": True,
                "lift_success": True,
                "hold_1s_success": True,
                "hold_5s_success": key == phase,
                "peak_tip_force_N": 10,
                "drop_after_lift": False,
            }
            for key in ("eval_dagger", "eval_retention")
        ]
        (dest / "first_episode_scoring_audit.json").write_text(json.dumps(rows))
    assert compare(tmp_path)["gained_hold5"] == ["eval_retention"]
    assert compare(tmp_path)["lost_hold5"] == ["eval_dagger"]
    (tmp_path / "eval_retention/resets.jsonl").write_text("[1]")
    assert "gained_hold5" not in compare(tmp_path)


def test_contact_force_score_preserves_env_and_averages_fingers():
    from dexfly_training.hoi.control.rewards import (
        aggregate_finger_contact_forces,
        penalty_force,
    )

    names = ["thumb_a", "thumb_b", "index_a", "middle_a", "ring_a", "pinky_a"]
    links = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [2.0, 3.0, 5.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 60.0],
            [0.0, 5.0, 5.0, 5.0, 5.0, 5.0],
        ]
    )
    loads = aggregate_finger_contact_forces(links, names)
    valid = torch.tensor([True, True, True, False])
    expected = torch.tensor([0.0, 0.4, -0.6, 0.0])
    scores = penalty_force(loads, valid)
    torch.testing.assert_close(scores, expected)
    for i in range(len(loads)):
        torch.testing.assert_close(
            penalty_force(loads[i : i + 1], valid[i : i + 1]), expected[i : i + 1]
        )
    xyz = torch.nn.functional.pad(loads.unsqueeze(-1), (0, 2))
    torch.testing.assert_close(penalty_force(xyz, valid), expected)
    loads[2] = 5
    torch.testing.assert_close(penalty_force(loads, valid)[:2], scores[:2])


def test_default_teacher_recipe(tmp_path):
    import subprocess
    import sys

    def commands(*flags):
        output = subprocess.check_output(
            [
                sys.executable,
                str(ROOT / "training/scripts/run_force.py"),
                "--tasks",
                str(tmp_path),
                "--output",
                str(tmp_path / "out"),
                "--dry-run",
                *flags,
            ],
            text=True,
        )
        return {
            line.split(" ", 1)[0]: json.loads(line.split(" ", 1)[1])
            for line in output.splitlines()
        }

    def value(cmd, option):
        return cmd[cmd.index(option) + 1]

    default = commands()
    teacher = default["teacher"]
    original = commands("--teacher-only", "--unbounded-teacher-std")
    assert "--unbounded-teacher-std" in original["teacher"]
    original["teacher"].remove("--unbounded-teacher-std")
    assert original == {"teacher": teacher}
    config = Path(value(teacher, "--config"))
    assert config.name == "teacher.yaml"
    stage = yaml.safe_load(config.read_text())
    joint = yaml.safe_load(config.with_name("joint.yaml").read_text())
    assert stage == {
        **joint,
        "ppo": {**joint["ppo"], "min_learning_rate": 1e-6},
        "action_std_range": [0.03, 1.0],
        "current_contacts_only": True,
        "retention_weight": 0.5,
        "goal_lift_hold_weight": 3.0,
    }
    assert [
        stage[name + "_weight"]
        for name in ("hand", "object_position", "object_rotation", "object_pose_fine")
    ] == [1, 8, 6, 0]
    assert stage["ppo"]["learning_rate"] == 2e-4
    assert stage["save_interval"] == 50
    assert not stage.get("trajectory_slip", False)
    assert "--resume" not in teacher and "--current-contacts-only" in teacher
    assert value(teacher, "--iterations") == "5000"
    assert value(teacher, "--num-envs") == "8192"
    assert value(teacher, "--seed") == "42"
    assert value(default["dagger"], "--teacher").endswith("/teacher/model_4999.pt")
    assert value(default["eval_teacher"], "--checkpoint") == value(
        default["dagger"], "--teacher"
    )
    full = commands("--teacher-recipe", "full")
    assert value(full["teacher"], "--config").endswith("/full.yaml")
    assert value(full["teacher"], "--iterations") == "12200"
    assert value(full["dagger"], "--teacher").endswith("/teacher/model_12199.pt")
    assert "--current-contacts-only" not in full["teacher"]
    assert not (tmp_path / "out").exists()


def test_teacher_only_resume_counts_completed_updates(tmp_path):
    import subprocess
    import sys

    checkpoint = tmp_path / "model_1350.pt"
    torch.save({"iter": 1350}, checkpoint)
    result = subprocess.check_output(
        [
            sys.executable,
            str(ROOT / "training/scripts/run_force.py"),
            "--tasks",
            str(tmp_path),
            "--output",
            str(tmp_path / "run"),
            "--dry-run",
            "--teacher-only",
            "--resume-teacher",
            str(checkpoint),
        ],
        text=True,
    )
    assert len(result.splitlines()) == 1
    cmd = json.loads(result.split(" ", 1)[1])
    assert cmd[cmd.index("--iterations") + 1] == "3649"
    assert cmd[cmd.index("--resume") + 1] == str(checkpoint)


def test_object_only_switch_keeps_budget_and_handles_resume(tmp_path):
    import subprocess
    import sys

    base = [
        sys.executable,
        str(ROOT / "training/scripts/run_force.py"),
        "--tasks",
        str(tmp_path),
        "--output",
        str(tmp_path / "out"),
        "--dry-run",
        "--object-only-after",
    ]

    def commands(*args):
        output = subprocess.check_output([*base, *args], text=True)
        return {
            line.split(" ", 1)[0]: json.loads(line.split(" ", 1)[1])
            for line in output.splitlines()
        }

    def opt(cmd, flag):
        return cmd[cmd.index(flag) + 1]

    plan = commands()
    first, second = plan["teacher_initial"], plan["teacher"]
    assert opt(first, "--config").endswith("/teacher.yaml")
    assert opt(first, "--iterations") == "4000"
    assert opt(second, "--resume").endswith("/teacher_initial/model_3999.pt")
    assert opt(second, "--iterations") == "1000"
    assert opt(second, "--config").endswith("/object_only.yaml")
    assert opt(plan["dagger"], "--teacher").endswith("/teacher/model_4999.pt")
    assert all("--current-contacts-only" in c for c in [first, second])
    assert all(
        opt(first, k) == opt(second, k) for k in ["--seed", "--num-envs", "--sequences"]
    )
    obj = yaml.safe_load(Path(opt(second, "--config")).read_text())
    assert obj["reward_mode"] == "object_only" and obj["final_object_reward"]
    assert [
        obj[k + "_weight"]
        for k in ("object_position", "object_rotation", "object_pose_fine")
    ] == [16, 12, 8]
    assert obj["ppo"]["learning_rate"] == 5e-5
    assert not obj["reset_optimizer_on_resume"]
    for idx in [1350, 3999, 4500]:
        cp = tmp_path / f"model_{idx}.pt"
        torch.save({"iter": idx}, cp)
        stages = commands("4000", "--teacher-only", "--resume-teacher", str(cp))
        assert ("teacher_initial" in stages) == (idx < 3999)
        assert (
            sum(int(opt(cmd, "--iterations")) for cmd in stages.values()) == 4999 - idx
        )
        assert opt(next(iter(stages.values())), "--resume") == str(cp)

    smoke = commands("1", "--smoke", "--teacher-only")
    assert [opt(cmd, "--iterations") for cmd in smoke.values()] == ["1", "1"]
    assert opt(smoke["teacher"], "--resume").endswith("/model_0.pt")
    for flags in [
        ["0"],
        ["5001"],
        ["--teacher-recipe", "full"],
        ["--trained-teacher", "teacher.pt"],
    ]:
        assert (
            subprocess.run([*base, *flags], check=False, capture_output=True).returncode
            == 2
        )

def test_full_continuation_and_resume(tmp_path):
    import subprocess
    import sys

    def plan(*flags):
        result = subprocess.check_output([
            sys.executable, str(ROOT / "training/scripts/run_force.py"),
            "--tasks", str(tmp_path), "--output", str(tmp_path / "out"),
            "--dry-run", "--full-after", *flags,
        ], text=True)
        return {name: json.loads(cmd) for name, cmd in
                (line.split(" ", 1) for line in result.splitlines())}

    def option(cmd, flag):
        return cmd[cmd.index(flag) + 1]

    stages = plan()
    assert option(stages["teacher_initial"], "--iterations") == "5000"
    full = stages["teacher"]
    assert option(full, "--resume").endswith("/teacher_initial/model_4999.pt")
    assert option(full, "--config").endswith("/full.yaml")
    assert option(full, "--iterations") == "1000"
    assert "--current-contacts-only" not in full
    assert option(stages["dagger"], "--teacher").endswith("/teacher/model_5999.pt")
    assert option(plan("3000")["dagger"], "--teacher").endswith("/teacher/model_3999.pt")
    partial = tmp_path / "model_5499.pt"
    torch.save({"iter": 5499}, partial)
    resumed = plan("--resume-teacher", str(partial), "--teacher-only")
    assert option(resumed["teacher"], "--iterations") == "500"
    for idx in [2050, 4999, 5000, 6200]:
        path = tmp_path / f"model_{idx}.pt"
        torch.save({"iter": idx}, path)
        resumed = plan("--resume-teacher", str(path), "--teacher-only", "--iterations", "8000")
        assert ("teacher_initial" in resumed) == (idx < 4999)
        assert sum(int(option(c, "--iterations")) for c in resumed.values()) == 7999 - idx
        assert option(next(iter(resumed.values())), "--resume") == str(path)
