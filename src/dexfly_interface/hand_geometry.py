"""Hand joint order and bundled geometry needed for policy inference."""

import json
import os
from pathlib import Path


_NAMES = json.loads(Path(__file__).with_name("pregrasps.json").read_text())["joint_names"]
_FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def hand_joint_names(side="right"):
    if side not in ("right", "left"):
        raise ValueError(side)
    return [side + name[len("right"):] for name in _NAMES]


def fingertip_body_names(side="right"):
    if side not in ("right", "left"):
        raise ValueError(side)
    return [f"{side}_{finger}_fingertip" for finger in _FINGERS]


def hand_urdf(side="right"):
    if side not in ("right", "left"):
        raise ValueError(side)
    root = os.environ.get("SHARPA_HOI_ASSET_ROOT")
    path = (Path(root) / "generated" / f"{side}_sharpa_floating.urdf"
            if root else Path(__file__).with_name("geometry") / f"{side}_sharpa_floating.urdf")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
