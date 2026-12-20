"""Paths to external robot assets used by the HOI Isaac Lab recipe.

Assets live on shared storage and are not part of the source distribution.
"""

import os
from pathlib import Path

_DEFAULT_ROOT = Path(__file__).resolve().parents[4] / "assets/sharpa_floating_v1"
ASSET_DIR = Path(os.environ.get("SHARPA_HOI_ASSET_ROOT", _DEFAULT_ROOT)).expanduser()
GENERATED_DIR = ASSET_DIR / "generated"
SHARPA_WAVE_DIR = ASSET_DIR / "sharpa_wave"


def usd_cache_dir(side: str = "right") -> str:
    root = Path(os.environ.get("SHARPA_HOI_USD_CACHE", "~/.cache/dexfly_interface/hoi_usd"))
    return str(root.expanduser() / f"{side}_sharpa_wave")


def franka_sharpa_urdf(side: str = "right") -> str:
    path = GENERATED_DIR / f"fr3_with_{side}_sharpa_wave.urdf"
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path)
