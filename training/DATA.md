# Prepare DexX-Force

Use Python 3.11 from the repository root. The data tools use CPU Python.
Run Isaac Lab separately for training. Keep the same absolute data paths
available to both environments.

## Get the public data

Choose a writable directory outside the checkout. If you already have the
DexX-Force shards and prepared USDs, set `DEXX_FORCE` to that directory and
skip to [Prepare training tasks](#prepare-training-tasks).

```bash
python -m pip install -e '.[data]'
export DEXX_FORCE="$HOME/datasets/DexX-Force"
python -c 'import sys; from dexfly_training.dexx_force_reader import download; download(sys.argv[1], source="dexonomy", include_context=True, include_assets=True)' "$DEXX_FORCE"
```

The reader opens [DexX-Force](https://huggingface.co/datasets/Ruoqu/DexX-Force)
tar shards directly. It uses `manifests/dexonomy.jsonl`, `context_files.jsonl`,
`episodes/dexonomy/` and `context/`. The archive supplies recorded scales and
asset paths. Build the object geometry once from [Dexonomy](https://huggingface.co/datasets/JiayiChenPKU/Dexonomy)
using the dataset's own script. This step writes meshes and USDs under
`assets/objects/dexonomy/` and replaces existing files there.

```bash
python "$DEXX_FORCE/prepare_assets.py" --dataset-dir "$DEXX_FORCE" \
  --download-dexonomy --usd --all
```

For an existing DGN_5k extraction, replace `--download-dexonomy` with
`--dexonomy-root /path/to/DGN_5k`. The [31-object evaluation example](README.md#grasp-evaluation-from-pregrasp)
can use this directory directly.

## Prepare training tasks

Choose a new output directory. The command converts references, extracts
measured contact times, and creates the train and evaluation splits in one pass.

```bash
export PREPARED="$HOME/datasets/dexfly-prepared"
python training/scripts/prepare_data.py --dataset-dir "$DEXX_FORCE" \
  --output "$PREPARED" --seed 42
```

The converter matches the episode's `object_asset` and `visual_mesh` to its
Dexonomy object and case. It reads the paired `retargeted_sharpa_reference`
before arm alignment. The resulting hand has 22 finger joints and a free wrist.
The converted references link to the prepared geometry. Keep the dataset in place.
To move to another machine with different paths, regenerate the tasks there.

For each reference, the first eligible recorded execution supplies the first
finger-object force above 0.5 N. Executions with contact in frames 0–5 lack
enough approach time. The student takes over five control frames before contact.
The teacher supplies action labels online.

| Output under `$PREPARED` | Expected with seed 42 and the tested release |
| --- | --- |
| `hand/manifest.json` | 2,954 references from 767 objects |
| `contacts.json` | 2,679 references with measured timing |
| `tasks/teacher_train.json` | 2,399 references from 614 objects |
| `tasks/student_dagger.json` | 2,048 references from 596 objects |
| `tasks/student_train64.json` | First 64 DAgger references for PPO |
| `tasks/teacher_eval.json` and `tasks/student_eval256.json` | Same 256 references from 121 objects |

Check `$PREPARED/tasks/summary.json` and continue to [training](README.md#dexx-force-training).
The split excludes evaluation object IDs from both training pools. This applies
to fresh runs. Pretrained checkpoints have their own training history.
