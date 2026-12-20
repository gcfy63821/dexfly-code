"""Turn frozen-teacher physical contacts into reference-clock goal labels."""
import json
from pathlib import Path

import numpy as np

def build(mode, *, manifest, trace, target):
    rows = json.loads((manifest).read_text())
    with np.load(trace) as source:
        if "task_ids" in source and source["task_ids"].tolist() != [row.get("task_id") or row.get("key") for row in rows]:
            raise ValueError("Contact trace task IDs differ from manifest")
        index = source["reference_index"]
        force = source["force_n"]
        position = source["contact_pos_palm_m"]
        valid = source["contact_valid"]
    count = len(rows)
    if (index.shape != force.shape[:2] or force.shape != (len(index), count, 5)
            or position.shape != force.shape + (3,) or valid.shape != force.shape):
        raise ValueError(f"Contact trace shape differs: {mode}")
    if not np.isfinite(force).all() or not np.isfinite(position).all():
        raise ValueError("Nonfinite contact source")
    lengths = np.asarray([row["reference_control_steps"] for row in rows], dtype=np.int32)
    maxlen = int(lengths.max())
    state = np.zeros((count, maxlen, 5), dtype=bool)
    pos = np.zeros((count, maxlen, 5, 3), dtype=np.float32)
    pos_valid = np.zeros((count, maxlen, 5), dtype=bool)
    raw = np.zeros_like(state)
    for episode, length in enumerate(lengths):
        # The evaluator keeps the terminal reference index during HOLD5, while
        # training teacher rollouts use only 30 post-reference control steps.
        # Compile both banks from the same terminal window.
        duration = int(length - 1 + (30 if mode == "legacy" else 0) + 30)
        if duration > len(index):
            raise ValueError(f"Contact trace ends before the matched hold window for task {episode}")
        sequence = index[:duration, episode]
        if sequence.min() < 0 or sequence.max() >= length:
            raise ValueError(f"Reference clock outside task {episode}")
        for frame in range(length):
            ticks = np.flatnonzero(sequence == frame)
            if not len(ticks):
                if frame:
                    raw[episode, frame] = raw[episode, frame - 1]
                    pos[episode, frame] = pos[episode, frame - 1]
                    pos_valid[episode, frame] = pos_valid[episode, frame - 1]
                continue
            tick = int(ticks[-1])
            raw[episode, frame] = force[tick, episode] >= .5
            pos[episode, frame] = position[tick, episode]
            pos_valid[episode, frame] = valid[tick, episode]
        # A three-control-step majority filter suppresses isolated contact flicker.
        for frame in range(length):
            begin, end = max(0, frame - 1), min(length, frame + 2)
            state[episode, frame] = raw[episode, begin:end].sum(0) >= (end - begin + 1) // 2
        pos_valid[episode, :length] &= state[episode, :length]
        pos[episode, :length] *= pos_valid[episode, :length, :, None]
        state[episode, length:] = state[episode, length - 1]
        pos[episode, length:] = pos[episode, length - 1]
        pos_valid[episode, length:] = pos_valid[episode, length - 1]
    if not np.isfinite(pos).all():
        raise ValueError("Nonfinite contact bank")
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, state=state, pos=pos, pos_mask=pos_valid,
                        lengths=lengths, task_ids=np.asarray([r.get("task_id") or r["key"] for r in rows]))
    stats = dict(mode=mode, tasks=count, terminal_hold_control_steps=30,
                 reference_prefix_control_steps=30 if mode=="legacy" else 0,
                 positive_state=int(state.sum()),
                 positive_positions=int(pos_valid.sum()),
                 position_coverage=float(pos_valid.sum() / max(1, state.sum())),
                 raw_positive=int(raw.sum()), goal_bank=str(target))
    target.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("precontact", "legacy"), default="precontact")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.mode, manifest=args.manifest, trace=args.trace, target=args.output)
