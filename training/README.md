# Training

All commands below run from the repository root. Supply your own prepared data paths; no internal workspace mount is assumed. Use the Isaac Lab Python launcher for simulation commands.

## Prepare references

Follow [data preparation](DATA.md). The output includes teacher descriptors and student train/evaluation manifests. Inspect its `summary.json` and manifest before training. The dataset converter needs matching prepared object geometry.

## Teacher

The included `src/dexfly_training/teacher_config.yaml` and `teacher_settings.json` define the starting recipe. Teacher training uses privileged simulation state and PPO:

The default recipe enables hand tracking, reference-conditioned finger contact, no-slip, and excessive-force rewards, following the earlier teacher reward recipe. `force_weight: 0` is intentional: the contact reward adapter replaces the older bounded-force term. The shipped `checkpoints/teacher/model.pt` was trained with an earlier object-only recipe; changing this config does not change those weights.

```bash
ISAAC_PY=/path/to/isaaclab/python.sh
$ISAAC_PY training/scripts/train_teacher.py \
  --config src/dexfly_training/teacher_config.yaml \
  --settings src/dexfly_training/teacher_settings.json \
  --sequences /path/to/prepared-tasks/teacher_train.json \
  --output /path/to/runs/teacher --seed 42
```

`teacher_train.json` is the generated descriptor list. Start with `--sequences /path/to/prepared-tasks/teacher_smoke4.json --smoke --num-envs 2 --iterations 2` to verify the simulator and assets.

## Distilled student

Initialize a fresh joint-prompt actor, then collect teacher-labeled student rollouts. The right/left option trains two separate actors from paired data:

```bash
python training/scripts/initialize_student.py --settings src/dexfly_training/teacher_settings.json \
  --output /path/to/runs/student_init.pt --seed 42
$ISAAC_PY training/scripts/distill_student.py --teacher /path/to/runs/teacher/model.pt \
  --student-init /path/to/runs/student_init.pt \
  --manifest /path/to/prepared-tasks/student_train64.json \
  --output /path/to/runs/student --episodes 20 --seed 42
# Add --architecture transformer --paired-left for paired right/left distillation.
```

`distill_student.py` fixes the local-history and desired-joint-goal recipe. `training/scripts/train_joint_prompt.py` continues a distilled student with grasp reinforcement learning; give it the student, teacher, and manifest paths and choose a new output directory. It does not alter the teacher.

For masked joint, fingertip, or combined goals, run `training/scripts/train_masked_student.py --help`. The combined mode also needs a teacher-generated contact-target bank from `training/scripts/build_contact_targets.py`. The masked training driver requires `--isaac-run /path/to/Isaac-Lab/python.sh` and saves every round in its output directory.

These commands are release entry points for the archived recipes. A complete fresh Isaac training run from this standalone checkout has not yet been verified on a compatible GPU host; the CPU tests and checkpoint loading do pass.
