"""Anatomical hand landmarks used by a training initialization helper."""

SKELETON_LINKS = ["right_thumb_" + suffix for suffix in ("MC", "PP", "DP", "fingertip")] + [
    f"right_{finger}_{suffix}"
    for finger in ("index", "middle", "ring", "pinky")
    for suffix in ("PP", "MP", "DP", "fingertip")
]
