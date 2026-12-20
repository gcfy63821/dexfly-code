"""Twenty Sharpa link-origin landmarks in the palm frame, in metres."""

import torch

from dexfly_interface.hoi.benchmark.hand_fk import HandFK

# Four anatomical landmarks per finger; no virtual FE/AA links or duplicate palm point.
SKELETON_LINKS = ["right_thumb_" + s for s in ("MC", "PP", "DP", "fingertip")] + [
    f"right_{finger}_{s}"
    for finger in ("index", "middle", "ring", "pinky")
    for s in ("PP", "MP", "DP", "fingertip")
]
TIP_INDICES = [3, 7, 11, 15, 19]


def skeleton_targets(q, device="cpu"):
    q = torch.as_tensor(q, device=device, dtype=torch.float32)
    fk = HandFK(device)
    positions = fk.link_poses(q, SKELETON_LINKS)[..., :3, 3]
    if not torch.allclose(positions[:, TIP_INDICES], fk(q), atol=1e-5):
        raise ValueError("Skeleton and fingertip commands use different frames")
    return positions
