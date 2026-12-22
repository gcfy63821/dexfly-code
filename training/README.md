# Training

Run the commands below from the repository root with prepared data paths. Use the Isaac Lab Python launcher for simulation commands.

## Prepare references

Follow [data preparation](DATA.md). The output includes teacher descriptors and student train/evaluation manifests. Inspect its `summary.json` and manifest before training. The dataset converter needs matching prepared object geometry.

## Teacher

Teacher training uses privileged simulation state and PPO. The released teacher followed two reward phases:

| Phase | Release config | Active environment rewards |
| --- | --- | --- |
| Joint pretraining | `src/dexfly_training/teacher_config.yaml` | Hand tracking (1), object position (8), object rotation (6), bounded contact force (0.1), slip (0.1), and the standard control terms |
| Object-only continuation | `src/dexfly_training/teacher_object_only.yaml` | Object position (16), object rotation (12), fine pose (8), and final object (1) |

The original teacher switched reward phases after approximately 1,200 PPO updates, then continued through several data, randomization, and button-timing runs. The shipped `checkpoints/teacher/model.pt` is from that lineage. Its `params/hand_motion.json` records the **final object-only phase**. These two release configs show the reward transition; the historical runs also changed data and curricula.

`teacher_settings.json` supplies the robot and action settings. To train the two reward phases on prepared references, use separate output directories and resume the first phase checkpoint for the second:

```bash
ISAAC_PY=/path/to/isaaclab/python.sh
$ISAAC_PY training/scripts/train_teacher.py \
  --config src/dexfly_training/teacher_config.yaml \
  --settings src/dexfly_training/teacher_settings.json \
  --sequences /path/to/prepared-tasks/teacher_train.json \
  --output /path/to/runs/teacher_joint --iterations 1200 --seed 42

$ISAAC_PY training/scripts/train_teacher.py \
  --config src/dexfly_training/teacher_object_only.yaml \
  --settings src/dexfly_training/teacher_settings.json \
  --sequences /path/to/prepared-tasks/teacher_train.json \
  --resume /path/to/runs/teacher_joint/model_1200.pt \
  --output /path/to/runs/teacher_object_only --iterations 1000 --seed 42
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

`distill_student.py` fixes the local-history and desired-joint-goal recipe. `training/scripts/train_joint_prompt.py` continues a distilled student with grasp reinforcement learning; give it the student, teacher, and manifest paths and choose a new output directory. The teacher remains frozen.

For masked joint, fingertip, or combined goals, run `training/scripts/train_masked_student.py --help`. The combined mode also needs a teacher-generated contact-target bank from `training/scripts/build_contact_targets.py`. The masked training driver requires `--isaac-run /path/to/Isaac-Lab/python.sh` and saves every round in its output directory.

These commands are release entry points for the archived recipes. CPU tests and checkpoint loading pass; full Isaac training validation on a compatible GPU host is pending.
