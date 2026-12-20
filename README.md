# DexFly Interface

Independent Sharpa pure-hand simulation code for DexX-Force/Dexonomy reference conversion, SONIC teacher training, goal-conditioned student distillation, joint-prompt PPO continuation, masked-goal students, and pregrasp/button/student inference. Python code in this repository does not import `dexhand_hoi_learning` or `coco-dex-s0`. Isaac Lab, RSL-RL, PyTorch, object assets and a data mount remain runtime dependencies for simulation.

## What is included

| Component | Entry point | Data/model |
| --- | --- | --- |
| DexX-Force → pure right Sharpa hand | `dexfly_interface.convert_dexx_force` | 22 hand joints, free wrist, object pose; no FR3 joints |
| Published Dexonomy → task lists | `dexfly_interface.data` | 8,871 references, 867 objects; seed 42 makes 64 train and 256 student evaluation references |
| Fresh SONIC teacher PPO | `dexfly_interface.teacher_train` | `teacher_config.yaml`, `teacher_settings.json`, bundled Sharpa asset |
| Desired-q online DAgger | `dexfly_interface.distill_train` | H8×129 feedback and fixed 22D joint goal; 22 joint actions |
| Joint-prompt stable grasp PPO | `dexfly_interface.joint_prompt_train` | 64 PPO updates from a DAgger student; frozen historical seeds 42/43 included |
| Masked J/F and mixed U1 DAgger | `dexfly_interface.mask_train` | H8×107 feedback; explicit finger and modality masks |
| Right/left paired DAgger | `dexfly_interface.distill_train --architecture transformer --paired-left` | One right physical rollout/replay; separate mirrored left optimizer |
| Inference and button flow | `dexfly_interface.inference`, `dexfly_interface.button_grasp` | Absolute 22D joint targets in radians |

`checkpoints/` contains the historical final joint-prompt seeds 42/43, masked J/F/U1, paired Transformer right/left seeds 42/43, the mixed-data teacher used by the historical distillation, and the original hand-goal initialization. `checkpoints/INDEX.json` records their source paths. These are historical checkpoints; new Dexonomy-only teacher/student scores require new simulation runs. The paired left policy was trained on mirrored right DAgger samples, without left teacher labels or left on-policy physical visits.

## Data and training

From the repository root, with the published cleaned dataset mounted:

```bash
export DEXFLY_ROOT=$PWD
export DEXFLY_RUN=/mnt/cpfs/workspace/rq_ws/outputs/dexfly_interface_new
export ISAAC_RUN=/mnt/cpfs/workspace/DataEngine/scripts/run_isaac.sh
export PYTHONPATH=$DEXFLY_ROOT/src:/mnt/cpfs/workspace/DataEngine/.runtime/system0_v1_extra:/mnt/cpfs/workspace/DataEngine/.runtime/IsaacLab/source/isaaclab_rl:/mnt/cpfs/workspace/DataEngine/.runtime/IsaacLab/source/isaaclab_tasks
export LD_LIBRARY_PATH=$DEXFLY_ROOT/assets/isaac_runtime_libs_v1/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}

python -m dexfly_interface.data --output "$DEXFLY_RUN/data" --seed 42
python -m dexfly_interface.init_student \
  --settings "$DEXFLY_ROOT/src/dexfly_interface/teacher_settings.json" \
  --output "$DEXFLY_RUN/student_init.pt"

bash "$ISAAC_RUN" -m dexfly_interface.teacher_train \
  --config "$DEXFLY_ROOT/src/dexfly_interface/teacher_config.yaml" \
  --settings "$DEXFLY_ROOT/src/dexfly_interface/teacher_settings.json" \
  --sequences "$DEXFLY_RUN/data/teacher_train.json" --output "$DEXFLY_RUN/teacher" \
  --num-envs 8192 --iterations 5000 --seed 42 --headless
```

The current workspace stages the system GL runtime libraries under `assets/isaac_runtime_libs_v1/`; that directory is excluded from the code repository. On another host, install or stage compatible system GL libraries and adjust `LD_LIBRARY_PATH`.

Select the actual saved teacher checkpoint after training. The packaged `checkpoints/teacher_mixed_v1/model.pt` may instead be used to reproduce the historical mixed-data teacher lineage; it is not a Dexonomy-only trained teacher. The packaged checkpoint has its original `params/` directory.

```bash
export TEACHER_CKPT=$DEXFLY_RUN/teacher/model_4999.pt
bash "$ISAAC_RUN" -m dexfly_interface.distill_train \
  --teacher "$TEACHER_CKPT" --student-init "$DEXFLY_RUN/student_init.pt" \
  --manifest "$DEXFLY_RUN/data/student_train64.json" --output "$DEXFLY_RUN/dagger" \
  --algorithm dexx --context desired_q --episodes 20 \
  --replay-path "$DEXFLY_RUN/dagger_replay.pt" --seed 42 --headless

bash "$ISAAC_RUN" -m dexfly_interface.joint_prompt_train \
  --teacher "$TEACHER_CKPT" \
  --student "$DEXFLY_RUN/dagger/episode_020/final/student.pt" \
  --manifest "$DEXFLY_RUN/data/student_train64.json" --output "$DEXFLY_RUN/joint_prompt_seed42" \
  --seed 42 --updates 64 --headless
```

For simultaneous right/left Transformer distillation, run `distill_train` with a new output and replay path, adding `--architecture transformer --paired-left --symmetry-mapping "$DEXFLY_ROOT/assets/symmetry_mapping.yaml"`. The left checkpoint is `episode_020/left_final/student.pt`. Resume with `--resume` pointing at the previous `episode_NNN/final` folder, `--episode-offset`, and its replay file; the left optimizer restores from the sibling `left_final` folder. The action and hand mapping is measured and documented in `assets/symmetry_mapping.yaml`.

The original DexX-Force archive can also be converted directly. Use `--copy-assets` for a self-contained converted output; the default links the published cleaned object assets. The converter reads the original `retargeted_sharpa_reference`, preserving wrist/object frames. A one-reference sample was compared array by array against the published cleaned version.

```bash
python -m dexfly_interface.convert_dexx_force \
  --source-root /mnt/cpfs/workspace/rq_ws/outputs/hf_hand_arm_tactile_strict_grasp_20261121 \
  --cleaned-asset-root /mnt/oss/datasets/hoi/dexonomy-sharpa/grasp1000-hand-only-v1-20261209 \
  --output "$DEXFLY_RUN/dexonomy_from_dexx" --copy-assets
```

## Masked students

`mask_train` runs the historical 20-round beta schedule (four rounds each at 1/.75/.5/.25/0), online teacher labels, a 200k FIFO replay, five replay epochs and 512-sample batches. The new Dexonomy panel has only precontact tasks; add `--train-legacy` only when a separate compatible legacy manifest exists. Use distinct output roots per experiment.

```bash
python -m dexfly_interface.mask_train --arm s1_masked_joint \
  --teacher "$TEACHER_CKPT" --train-precontact "$DEXFLY_RUN/data/student_train64.json" \
  --output-root "$DEXFLY_RUN/mask_joint" --rounds 20 --seed 42
```

Replace `s1_masked_joint` with `s3_masked_tip` for fingertip goals. `u1_mixed` additionally requires a contact bank from an *independent frozen-teacher rollout*. Generate it before U1 training:

```bash
python -m dexfly_interface.mask_update --arm s1_masked_joint --round 0 --device cpu \
  --output-root "$DEXFLY_RUN/contact_bank_init"
bash "$ISAAC_RUN" -m dexfly_interface.mask_collect \
  --manifest "$DEXFLY_RUN/data/student_train64.json" \
  --checkpoint "$DEXFLY_RUN/contact_bank_init/arms/s1_masked_joint/round_00/student.pt" \
  --teacher "$TEACHER_CKPT" --arm s1_masked_joint --round 1 --beta 1 \
  --record-contact-trace --output "$DEXFLY_RUN/contact_bank_teacher" --headless
python -m dexfly_interface.make_contact_bank --mode precontact \
  --manifest "$DEXFLY_RUN/data/student_train64.json" \
  --trace "$DEXFLY_RUN/contact_bank_teacher/contact_teacher_trace.npz" \
  --output "$DEXFLY_RUN/contact_bank_precontact.npz"
python -m dexfly_interface.mask_train --arm u1_mixed \
  --teacher "$TEACHER_CKPT" --train-precontact "$DEXFLY_RUN/data/student_train64.json" \
  --contact-bank-precontact "$DEXFLY_RUN/contact_bank_precontact.npz" \
  --output-root "$DEXFLY_RUN/mask_mixed" --rounds 20 --seed 42
```

U1 requires at least one active modality. A valid target of zero is represented by a value of zero *and an active mask*; an absent target has an inactive mask. No all-zero vector is interpreted as an empty prompt. The U1 contact bank is a simulation-derived teacher target, not a directly observable hardware command.

## Inference and button takeover

`StudentRuntime` loads each packaged student without Isaac Lab. It accepts a calibrated 107D local measured frame; the joint-prompt checkpoints append a fixed 22D desired-q target, normalized by the checkpoint's action offset and scale, to make H8×129. `observations.local_frame_from_measurements` builds that frame from q, dq, the normalized previously applied action, measured palm pose, five fingertip force vectors and sensor orientations. `ButtonGraspInterface` holds a specified pregrasp q while button=0, resets its history on button press, then runs the student while button=1; release resets history and returns to pregrasp. The caller supplies the wrist trajectory and applies the robot's action smoothing, limits and PD control exactly once. `ReferenceGrasp` reads the wrist path, final CLOSE goal and source anchor from a pure-hand reference. `make_pregrasp` opens that anchor using physical joint limits and the original opening rule.

```python
from dexfly_interface.button_grasp import ReferenceGrasp, ButtonGraspInterface
reference = ReferenceGrasp("/path/to/reference.npz")
q_pre = reference.make_pregrasp(joint_names, joint_limits_rad, opening_fraction=0.5)
controller = ButtonGraspInterface("checkpoints/joint_prompt/seed42/student.pt", q_pre, reference.goal_q)
controller.reset()
for tick in range(len(reference.q)):
    wrist = reference.wrist(tick)
    q_target = controller.step(calibrated_local_frame_107[tick], button=(tick >= reference.takeover_index))
    # Send wrist and q_target through the existing robot/simulator command pipeline.
```

## Verification and limits

On 2026-12-20, the independent data preparer resolved all 8,871 references and wrote its 64/256 lists. The raw converter's one-reference smoke matched all 16 cleaned NPZ arrays. CPU forward passes loaded the packaged joint-prompt, masked J/F/U1 and paired right/left student checkpoints and produced finite 22D outputs. Masked and U1 initializers ran on CPU. Six release tests passed, including joint-prompt normalization, masked-value invariance, button reset, synthetic masked/U1 replay updates, and paired right/left optimizer resume. A local Isaac smoke attempt stopped before environment creation: this PPU host's Kit reported CUDA context failure and `ERROR_INCOMPATIBLE_DRIVER` for Vulkan; the attempt is recorded at `/mnt/cpfs/workspace/rq_ws/outputs/dexfly_interface_smoke_20261220/mask_collect/smoke_status.json`. The full Isaac training and evaluation loops were previously checked in the source recipe on PRO 5000; they have **not** been rerun end to end from this newly assembled repository. This repository provides training and deployment code and historical weights, not new performance claims.
