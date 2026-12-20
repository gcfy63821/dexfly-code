# Dexonomy hand-only data

The conversion input is the [DexX-Force dataset](https://huggingface.co/datasets/Ruoqu/DexX-Force), which preserves Dexonomy-derived right-hand Sharpa references. Download the archive and use `training/scripts/convert_dexonomy.py` with a matching prepared object-asset version:

```bash
python training/scripts/convert_dexonomy.py --source-root /path/to/DexX-Force \
  --cleaned-asset-root /path/to/prepared-dexonomy-assets \
  --output /path/to/hand-only-dexonomy --copy-assets
python training/scripts/prepare_data.py --cleaned-root /path/to/hand-only-dexonomy \
  --output /path/to/prepared-tasks --seed 42
```

The asset root must contain `manifest.json` plus the `objects/` files referenced by that manifest. The converter matches `(object_id, source_case_id, placement_trial)` and stops on a missing asset; it does not invent geometry. Without `--copy-assets`, the output uses an absolute symlink to the asset root. Use `--copy-assets` for a movable output.

Each output reference NPZ contains 22 finger joints, a free wrist reference, object pose, phases, and 30 Hz timestamps. The object USD and visual mesh are separate files. The preparation step writes teacher descriptors and student train/evaluation lists. Its CLOSE-phase takeover time is a timing proxy, not a measured contact timestamp.

The previously prepared research pool contained 8,871 references from 867 objects. The currently public DexX-Force release has 2,954 unique Dexonomy references from 767 objects; it cannot by itself regenerate the larger pool. Data licenses and geometry provenance follow their upstream sources. Do not treat a new split as an unseen-object benchmark without auditing all training exposure.
