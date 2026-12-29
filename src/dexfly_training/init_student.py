"""Initialize an H8x129 joint-prompt student from random weights."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    import torch

    payload = initialize(json.loads(args.settings.read_text()), args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(args.output)


def initialize(settings, seed):
    import torch

    from dexfly_training.hoi.interaction.interface_student import InterfaceStudent

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = InterfaceStudent("contact_establishment_q", history_length=8)
    return {
        "student_state_dict": model.state_dict(),
        "action_scale": torch.tensor(settings["action_scale"], dtype=torch.float32),
        "action_offset": torch.tensor(settings["action_offset"], dtype=torch.float32),
        "metadata": {
            "interface": "contact_establishment_q",
            "frame_width": 129,
            "history_length": 8,
            "context_mode": "desired_q",
            "joint_names": settings["joint_names"],
            "num_grasps": 0,
            "initialization": "fresh random weights",
            "student_observation": "H8x129: 107 proprioception/tactile + fixed desired q22",
            "actor_oracle_object_state": False,
        },
    }


if __name__ == "__main__":
    main()
