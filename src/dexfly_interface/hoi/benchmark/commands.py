"""Typed, finite command payload validation shared by Agent and simulator calls.

No simulator state is read here. Coordinates are object-local metres; normals
are unit vectors; fixed row order identifies fingers and collision links.
"""

import torch

INTERFACES = ("sparse", "goal", "hand_pose", "skill_id", "fingertips", "contact")
SKILL_NAMES = ("pinch2", "tripod3", "unconstrained_grasp")
CONTACT_LINKS = (
    "hand_C_MC",
    "thumb_MC",
    "thumb_PP",
    "thumb_DP",
    "thumb_elastomer",
    "index_MCP_VL",
    "index_PP",
    "index_MP",
    "index_DP",
    "index_elastomer",
    "middle_MCP_VL",
    "middle_PP",
    "middle_MP",
    "middle_DP",
    "middle_elastomer",
    "ring_MCP_VL",
    "ring_PP",
    "ring_MP",
    "ring_DP",
    "ring_elastomer",
    "pinky_MC",
    "pinky_MCP_VL",
    "pinky_PP",
    "pinky_MP",
    "pinky_DP",
    "pinky_elastomer",
)


def validate_command(interface, num_envs, device, **payload):
    if interface not in INTERFACES:
        raise ValueError(f"unknown command interface: {interface}")
    shapes = {
        "phase": (num_envs,),
        "goal_height": (num_envs, 1),
        "q_seed": (num_envs, 22),
        "hand_pose": (num_envs, 22),
        "skill_id": (num_envs,),
        "fingertips": (num_envs, 5, 3),
        "fingertip_mask": (num_envs, 5),
        "finger_roles": (num_envs, 5),
        "contact_points": (num_envs, len(CONTACT_LINKS), 3),
        "contact_normals": (num_envs, len(CONTACT_LINKS), 3),
        "contact_mask": (num_envs, len(CONTACT_LINKS)),
    }
    required = {
        "sparse": ("q_seed",),
        "goal": (),
        "hand_pose": ("hand_pose",),
        "skill_id": ("skill_id",),
        "fingertips": ("fingertips", "fingertip_mask", "finger_roles"),
        "contact": ("contact_points", "contact_normals", "contact_mask"),
    }[interface]
    required = ("phase", "goal_height", *required)
    missing = [name for name in required if payload.get(name) is None]
    if missing:
        raise ValueError(f"{interface} command requires {missing}")
    unknown = set(payload) - shapes.keys()
    if unknown:
        raise ValueError(f"unknown command fields: {sorted(unknown)}")
    result = {}
    for name, value in payload.items():
        if value is None:
            continue
        tensor = torch.as_tensor(value, device=device)
        if tensor.shape != shapes[name] or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name}: expected finite values with shape {shapes[name]}")
        result[name] = tensor
    for name, maximum in (("phase", 3), ("skill_id", len(SKILL_NAMES) - 1), ("finger_roles", 1)):
        if name in result:
            value = result[name]
            if bool(((value < 0) | (value > maximum) | (value != value.long())).any()):
                raise ValueError(f"{name} must contain integers in [0,{maximum}]")
            result[name] = value.long()
    for name in ("fingertip_mask", "contact_mask"):
        if name in result:
            if bool(((result[name] != 0) & (result[name] != 1)).any()):
                raise ValueError(f"{name} must contain boolean values")
            result[name] = result[name].bool()
    if bool((result["goal_height"] < 0).any()):
        raise ValueError("goal_height must be nonnegative")
    if "contact_normals" in result and "contact_mask" in result:
        lengths = result["contact_normals"].float().norm(dim=-1)
        if bool(((lengths - 1).abs()[result["contact_mask"]] > 1e-3).any()):
            raise ValueError("active contact normals must be unit vectors")
    return result
