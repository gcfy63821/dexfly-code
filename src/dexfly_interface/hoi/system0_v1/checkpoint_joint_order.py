"""Per-checkpoint joint order requested for the restored button experiment."""

import json
from pathlib import Path


def read_joint_order(checkpoint_path):
    metadata_path = Path(checkpoint_path).parent / "params" / "hand_motion.json"
    metadata = json.loads(metadata_path.read_text())
    names = metadata.get("joint_names")
    if (
        not isinstance(names, list)
        or len(names) != 22
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != 22
    ):
        raise ValueError(f"Expected 22 unique finger joint names in {metadata_path}")
    return {
        "joint_names": names,
        "action_dim": 22,
        "source": str(metadata_path),
        "checkpoint": Path(checkpoint_path).name,
    }


def write_joint_order(checkpoint_path, order):
    path = Path(checkpoint_path).with_suffix(".joint_order.json")
    path.write_text(json.dumps(order, indent=2) + "\n")
    if json.loads(path.read_text()) != order:
        raise RuntimeError(f"Checkpoint joint-order sidecar verification failed: {path}")
    return path
