"""Train one supervised replay sweep after both online scene modes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dexfly_interface.checkpoint_io import prompt_name

from dexfly_interface.masked_goal import IndependentGoalStudent, ARMS

OUT = None
BASE = None


def initial_model(arm, device):
    saved = torch.load(BASE, map_location="cpu", weights_only=False)
    torch.manual_seed(42)
    model = IndependentGoalStudent(saved["action_scale"], saved["action_offset"], arm).to(device)
    model.load_hand_goal(BASE)
    return model


def init(arm, device):
    folder = OUT / "arms" / arm / "round_00"
    if folder.exists():
        raise ValueError(folder)
    folder.mkdir(parents=True)
    model = initial_model(arm, device)
    torch.save(dict(student_state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                    metadata=dict(arm=arm, online_dagger_round=0, base_checkpoint=str(BASE))),
               folder / "student.pt")
    print(json.dumps(dict(initial_checkpoint=str(folder / "student.pt"))))


def load_samples(path, arm):
    with np.load(path) as archive:
        keys = ("history", "goal_q", "finger_mask", "teacher_action")
        if "temporal" in arm:
            keys += ("temporal_q",)
        data = {key: archive[key].copy() for key in keys}
    n = len(data["history"])
    if n == 0 or any(len(value) != n for value in data.values()):
        raise ValueError(f"Inconsistent online samples: {path}")
    if (data["history"].shape[1:] != (8, 107) or data["goal_q"].shape[1:] != (22,)
            or data["finger_mask"].shape[1:] != (5,)):
        raise ValueError(f"Wrong input shape: {path}")
    if "temporal" in arm and data["temporal_q"].shape[1:] != (4, 22):
        raise ValueError(f"Wrong temporal input shape: {path}")
    if not np.isfinite(data["history"]).all() or not np.isfinite(data["teacher_action"]).all():
        raise ValueError(f"Nonfinite online samples: {path}")
    return data


def train(arm, round_index, device, modes):
    arm_root = OUT / "arms" / arm
    folder = arm_root / f"round_{round_index:02d}"
    previous = arm_root / f"round_{round_index-1:02d}"
    if folder.exists():
        raise ValueError(folder)
    if not (previous / "student.pt").is_file():
        raise FileNotFoundError(previous / "student.pt")
    chunks = []
    for mode in modes:
        scene = arm_root / f"samples_r{round_index:02d}_{mode}"
        if not (scene / "complete.json").is_file():
            raise FileNotFoundError(scene / "complete.json")
        chunks.append(load_samples(scene / "online_samples.npz", arm))
    current = {key: np.concatenate([piece[key] for piece in chunks], axis=0) for key in chunks[0]}
    replay_file = arm_root / "replay.pt"
    if round_index > 1:
        saved_replay = torch.load(replay_file, map_location="cpu", weights_only=False)
        if saved_replay["round"] != round_index - 1:
            raise ValueError("Replay does not correspond to prior completed round")
        old = saved_replay["data"]
        data = {key: np.concatenate((old[key], current[key]), axis=0)[-200000:]
                for key in current}
    else:
        data = {key: value[-200000:] for key, value in current.items()}
    n = len(data["history"])
    model = initial_model(arm, device)
    saved = torch.load(previous / "student.pt", map_location="cpu", weights_only=False)
    if prompt_name(saved["metadata"]["arm"]) != arm or saved["metadata"]["online_dagger_round"] != round_index - 1:
        raise ValueError("Checkpoint arm or round differs")
    model.load_state_dict(saved["student_state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-5)
    if round_index > 1:
        state = torch.load(previous / "optimizer.pt", map_location=device, weights_only=False)
        optimizer.load_state_dict(state)
    cpu = {key: torch.from_numpy(value) for key, value in data.items()}
    sampler = torch.Generator(device="cpu").manual_seed(4242 + round_index)
    model.train()
    loss_sum = 0.
    sample_visits = 0
    steps = 0
    for _ in range(5):
        order = torch.randperm(n, generator=sampler)
        for ids in order.split(512):
            h = cpu["history"][ids].to(device=device, dtype=torch.float32)
            q = cpu["goal_q"][ids].to(device=device, dtype=torch.float32)
            target = cpu["teacher_action"][ids].to(device=device, dtype=torch.float32)
            finger_mask = cpu["finger_mask"][ids].to(device=device, dtype=torch.float32)
            temporal = (cpu["temporal_q"][ids].to(device=device, dtype=torch.float32)
                        if "temporal" in arm else None)
            prediction = model(h, q, finger_mask, temporal)
            loss = (prediction - target).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite online DAgger loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            steps += 1
            loss_sum += float(loss.detach()) * len(ids)
            sample_visits += len(ids)
    folder.mkdir(parents=True)
    metadata = dict(arm=arm, online_dagger_round=round_index,
                    training_states="online beta-mixed student physical rollouts",
                    action_supervision="teacher action at each student-visited state",
                    reference_pool=[json.loads((arm_root / f"samples_r{round_index:02d}_{mode}" / "recipe.json").read_text())["manifest"] for mode in modes],
                    beta=[1., .75, .5, .25, 0.][(round_index - 1) // 4],
                    replay_capacity=200000, replay_size=n, replay_epochs=5,
                    replay_batch_size=512, optimizer="AdamW", learning_rate=5e-5,
                    weight_decay=1e-5, gradient_clip=1.,
                    samples_this_round=len(current["history"]), optimizer_steps=steps,
                    mean_action_mse=loss_sum / sample_visits, no_rl=True,
                    source_checkpoint=str(previous / "student.pt"))
    torch.save(dict(student_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    metadata=metadata), folder / "student.pt")
    torch.save(optimizer.state_dict(), folder / "optimizer.pt")
    torch.save(dict(round=round_index, data=data), replay_file)
    (folder / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    parser.add_argument("--round", type=int, required=True, help="0 initializes; 1..20 trains")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, default=Path(__file__).resolve().parents[2] / "checkpoints/student_init/student.pt")
    parser.add_argument("--modes", nargs="+", choices=("precontact", "legacy"), default=["precontact"])
    args = parser.parse_args()
    OUT = args.output_root
    BASE = args.base_checkpoint
    torch.set_num_threads(1)
    if args.round == 0:
        init(args.arm, args.device)
    elif 1 <= args.round <= 20:
        train(args.arm, args.round, args.device, args.modes)
    else:
        parser.error("Round must be 0..20")
