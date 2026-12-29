# Train DexFly from scratch

## DexX-Force training

Start with [Isaac Lab setup](../docs/SETUP.md) and [prepare DexX-Force](DATA.md)
once. Run the commands from the repository root. Keep `PREPARED` and `DEXX_FORCE`
from the data guide. Set `ISAAC_PY` to your Isaac Lab Bash launcher and choose a
new run directory.

```bash
export ISAAC_PY=/path/to/IsaacLab/python.sh
export TASKS="$PREPARED/tasks"
export RUN="$PWD/outputs/grasp"
python training/scripts/run_force.py --tasks "$TASKS" --output "$RUN" \
  --isaac-run "$ISAAC_PY" --seed 42
```

The command initializes both policies from scratch. Add `--dry-run` to inspect
the commands or use `--smoke` with a separate output directory for a short
simulation check. Add `--teacher-only` to stop before distillation.

| Stage | Default budget | Output under `$RUN` |
| --- | --- | --- |
| Teacher PPO | 5,000 updates | `teacher/model_4999.pt` |
| Optional Full continuation | 1,000 more updates with `--full-after 5000` | `teacher/model_5999.pt` |
| Student DAgger | 20 sweeps over 2,048 references | `dagger/episode_020/final/student.pt` |
| Student PPO | 64 updates on 64 references | `retention/update_0064/student.pt` |
| Evaluation | 256 references per policy | `complete.json` and per-stage logs |

### Continue with full rewards

For both stages in one run, add `--full-after 5000` to the command above.
The first checkpoint is saved in `teacher_initial/model_4999.pt` and DAgger
uses the final Full checkpoint. To extend a completed 5,000-update teacher
instead, keep its `params/` directory beside the checkpoint and run:

```bash
python training/scripts/run_force.py --tasks "$TASKS" --output "$RUN-full" \
  --isaac-run "$ISAAC_PY" --seed 42 --full-after 5000 \
  --resume-teacher "$RUN/teacher/model_4999.pt"
```

The switch restores normalization, both Adam states and curriculum progress.
Full starts at 5e-5 and continues adaptive KL scheduling. It enables all 14
reward terms, including fine pose, object progress and trajectory slip.
Retention and lift weights become 0.1 and 1.0. Full uses sensor history and
unbounded learned action noise. Pass `--current-contacts-only` to keep sampling
only current forces in both stages.

- To resume an interrupted run, use a new output directory and `--resume-teacher PATH`. Repeat `--full-after 5000` for a two-stage run.
- `--iterations N` sets the total update count across stages. Checkpoint indices start at zero. Resuming within Full preserves its adapted learning rate.
- To distill an existing teacher directly, use `--trained-teacher PATH` and a new output directory.
- To check the switch on 32 scenes, use `--smoke --full-after 1 --teacher-only`.

## Teacher

The [default configuration](../src/dexfly_training/configs/teacher.yaml)
uses 8,192 environments, seed 42, 32 control frames per update, five epochs
and minibatches of 1,024. The initial learning rate is 2e-4 with adaptive KL
target 0.008. The default teacher shares the adaptive rate between actor and critic,
with limits of `1e-6` and `1e-2`. The original run used a `1e-5`
floor through checkpoint 2150. The historical `--unbounded-teacher-std` option
restores both the original floor and unconstrained exploration. Learned action standard deviations stay within [0.03, 1.0].
The actor and critic receive 1,658 and 1,813 inputs. The actor controls 22 joints.

Hand tracking (1), object position (8), rotation (6), terminal pose (1),
contact force (0.1), retention (0.5) and lift (3) are active from the first
update. Retention requires two fingers each above 0.5 N on the object.
Lift rewards the fraction of the desired rise under the same contact condition.
The force term averages five finger scores independently per environment.
Only current forces are sampled. The policy retains eight observation frames.
Inspect `teacher/params/reward_terms.json`, `stage.yaml` and `agent.yaml` for
resolved settings.

### Grasp curriculum

The reset curriculum runs independently of the optional reward switch. At 32 control frames per update, the lower bound on the initial reference fraction falls from 30% to 0% over 15,000 frames (about 469 updates). The upper bound stays at 98%. This introduces earlier approach frames while retaining close and hold starts. Wrist jitter grows from zero to ±1 cm and ±5° over 32,000 frames, applied with probability 0.75 and ramped over 30 frames per episode. Shared planar augmentation reaches ±15 cm and ±90° after 48,000 frames. Mass varies from 10 to 150 g.

For DexX-Force DAgger the fingers start open. A scripted approach hands over five frames before measured contact. The executed action after handover is a linear blend of clipped teacher and student actions. Every stage still queries the frozen teacher on the current states. The following percentages describe reset amplitudes relative to the teacher limits.

| Sweeps | Teacher action weight | Wrist jitter | Shared planar transform |
| --- | ---: | ---: | ---: |
| 1–4 | 1.00 | 10% | 73.33% |
| 5–8 | 0.75 | 32.5% | 80% |
| 9–12 | 0.50 | 55% | 86.67% |
| 13–16 | 0.25 | 77.5% | 93.33% |
| 17–20 | 0 | 100% | 100% |

The launcher adds `--grasp-curriculum` to distillation and starts retention at full amplitude. Retention updates 1–5 warm up the critic before policy optimization. The two student evaluations use identical nominal resets on held-out objects. Read their HOLD5 counts in complete.json. Teacher lift_hold_05s measures a rise of at least 3 cm from reset and contact above 0.5 N on at least two fingers for a continuous 0.5 s. Compare within each metric. A low imitation loss alone cannot establish grasp success.

## Student and evaluation

The joint-prompt student uses a GRU with eight frames of 107 local features
and 22 target angles. The last CLOSE pose supplies the goal. Both student
evaluations use 30 frames of policy control followed by fixed PD targets and
report HOLD5. The teacher evaluation reports trajectory and contact diagnostics.

For paired right/left distillation, use `training/scripts/distill_student.py`
with `--architecture transformer --paired-left`. For masked prompts, see
`python training/scripts/train_masked_student.py --help`. Combined prompts use
a teacher contact bank built by `training/scripts/build_contact_targets.py`.

### Grasp evaluation from pregrasp

`training/scripts/evaluate_grasp.py` runs the frozen teacher from the recorded pregrasp pose through the reference wrist motion and a five-second hold. The main result is **lift success**: during the reference segment, the object rises at least 3 cm while two fingers each exceed 0.5 N of object contact summed across their links. The additional `sustained_lift_success` field requires at least 2 cm lift with two contacts for 0.5 seconds. HOLD5 requires at least 95% of the five-second hold frames to retain 2 cm lift and two contacts of at least 0.5 N each, with no continuous 0.2 s dip below 1 cm. The evaluator enables the support plate and hand–plate collision, uses the recorded finger takeover timing, and keeps all attempts in the denominator.

Run the shipped teacher on 31 objects at native scale and 250 g. To evaluate your own teacher, add `--checkpoint "$RUN/teacher/model_4999.pt"`. Grasp31 is a separate evaluation from the 256 held-out references in the default training workflow. Point
`--dataset-dir` at the [DexX-Force release](https://huggingface.co/datasets/Ruoqu/DexX-Force)
with its Dexonomy episode shards, context shards, and prepared object USDs.
See [data setup](DATA.md#get-the-public-data) for asset preparation.

```bash
python training/scripts/run_grasp_panel.py \
  --dataset-dir "$DEXX_FORCE" \
  --isaac-run "$ISAAC_PY" \
  --output outputs/grasp31
```

The bundled `data/grasp31.json` selects the recorded episodes and stores their
takeover timing and grasp offsets. The loader reads palm, object and right-hand
motion from the recorded execution, then reads the pregrasp immediately before
CLOSE from the paired retargeted hand reference. It centers the scene on the
table, generates local scene files under `inputs/`, and runs 26 precontact and
5 legacy tasks. All 31 objects occur in the released teacher’s training pool. The new seed-42 teacher split contains 26 of them. Use this example to check execution.

Use `--prepare-only` to inspect inputs without Isaac Lab. Use
`--sizes small native large --payload-grams 50 250 500 1000 1500 2000`
for the full sweep. Scaling keeps the object bottom fixed and moves the wrist
with the grasp site. Override `--checkpoint` and `--robot-usd` as needed.
Use a fresh output path when changing inputs. Repeating the same command
resumes completed mass groups. See `summary.json` for counts and
`per_episode.json` for individual outcomes. Each group also saves commands,
logs, CSV files and trajectories. The separate `evaluate_teacher.py` command
reports trajectory tracking diagnostics.
