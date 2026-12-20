"""Pure-data constants for the FR3 + Sharpa HA4 robot.

Deliberately free of ``isaaclab`` imports, so offline tooling can read the joint
tables and geometry without launching a simulator
(``scripts/data/check_reference_replay.py`` relies on this).

Constants that MUST stay in sync with the legacy repo / real robot:

* ``ARM_BASE_POS`` z = **0.415**, level with the table top, since 2026-09-01:
  the arm is being remounted at table height. It was 0.432 from 2026-07-16 while
  the real base sat 1.7 cm above the table, and every camera extrinsic fitted in
  that window is against the old value and has to be re-measured.

  This is not a free parameter. Demonstrations store joint angles, so moving the
  base moves the hand by the same 17 mm against an object that has not moved --
  13-50% of the hand's 3.3-13.2 cm grasp aperture. `dexx_release`'s
  ``deploy_config.py`` is the source for the retargeting side; this copy must
  match it.
* ``HAND_JOINT_SUFFIXES`` is the **cfg order** = real Sharpa SDK order. Do not
  sort it; the retarget pkl's ``opt_dof_pos`` is in exactly this order.
"""

from __future__ import annotations

##
# Geometry (env-local frame)
##

ARM_BASE_POS = (-0.1, 0.0, 0.415)  # level with TABLE_TOP_Z; see the module docstring
ARM_BASE_ROT = (1.0, 0.0, 0.0, 0.0)

TABLE_SIZE = (1.5, 2.4, 0.03)
TABLE_POS = (0.1, 0.0, 0.4)
TABLE_TOP_Z = TABLE_POS[2] + TABLE_SIZE[2] / 2.0  # 0.415

##
# Joint names
##

ARM_JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]

ARM_INIT_JOINT_POS = {
    "right": [0.24435, 0.17453, -0.13963, -2.14675, -1.78024, 1.83260, -0.05236],
    "left": [0.24435, 0.13963, -0.27925, -2.30383, 1.97222, 1.69297, -0.62832],
}

# cfg order == Sharpa SDK order. NEVER re-sort.
HAND_JOINT_SUFFIXES = [
    "thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    "index_MCP_FE",
    "index_MCP_AA",
    "index_PIP",
    "index_DIP",
    "middle_MCP_FE",
    "middle_MCP_AA",
    "middle_PIP",
    "middle_DIP",
    "ring_MCP_FE",
    "ring_MCP_AA",
    "ring_PIP",
    "ring_DIP",
    "pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
]

# Degrees, from the legacy `update_cfg_for_hand_side()` init pose.
HAND_INIT_JOINT_POS_DEG = {
    "thumb_CMC_FE": 94.33,
    "thumb_CMC_AA": -14.90,
    "thumb_MCP_FE": 27.79,
    "thumb_MCP_AA": -0.14,
    "thumb_IP": 10.44,
    "index_MCP_FE": 63.32,
    "index_MCP_AA": -4.95,
    "index_PIP": 28.80,
    "index_DIP": 19.52,
    "middle_MCP_FE": 26.46,
    "middle_MCP_AA": -10.42,
    "middle_PIP": 45.27,
    "middle_DIP": 14.61,
    "ring_MCP_FE": 24.44,
    "ring_MCP_AA": 7.01,
    "ring_PIP": 36.34,
    "ring_DIP": 22.85,
    "pinky_CMC": 5.25,
    "pinky_MCP_FE": 51.80,
    "pinky_MCP_AA": 8.72,
    "pinky_PIP": 35.61,
    "pinky_DIP": 29.33,
}

FINGER_NAMES = ["thumb", "index", "middle", "ring", "pinky"]

##
# Actuation
##

# Per-joint hand PD gains (N*m/rad, N*m*s/rad), rotor inertia and joint friction.
#
# Read out of the vendor's shipped USD and converted from USD's per-DEGREE drive
# convention (x 180/pi). The legacy `Right_final.usda` and the public hand
# release carry identical values, so this is one calibration, not two.
#
# Do NOT substitute the "stiffness=500, damping=30" figure from the legacy
# CLAUDE.md: it is off by ~2 orders of magnitude for this hand.
#
# ``armature`` is the load-bearing entry. URDF cannot express rotor inertia, so a
# URDF-imported hand gets armature=0 — and these finger links have inertias on
# the order of 1e-6 kg*m^2, so even a 0.2 N*m torque produces enough angular
# acceleration to tunnel straight through the PhysX joint limit within one
# 1/120 s step. Measured: 14 of 29 joints outside their limits after 100
# zero-action steps, one at 15 rad against a [0, 1.75] limit. Restored: 0 of 29.
HAND_GAINS = {  # suffix -> (stiffness, damping, armature, friction)
    "thumb_CMC_FE": (6.955, 0.2410, 0.00320, 0.132000),
    "thumb_CMC_AA": (13.201, 0.4516, 0.00320, 0.132000),
    "thumb_MCP_FE": (4.760, 0.1830, 0.00265, 0.104000),
    "thumb_MCP_AA": (6.622, 0.2080, 0.00265, 0.104000),
    "thumb_IP": (0.908, 0.0400, 0.00061, 0.024760),
    "pinky_CMC": (1.380, 0.0392, 0.00012, 0.013000),
}
_FINGER_ROLE_GAINS = {  # the four 4-finger roles
    "MCP_FE": (4.760, 0.1830, 0.00265, 0.104000),
    "MCP_AA": (6.622, 0.2080, 0.00265, 0.104000),
    "PIP": (0.908, 0.0400, 0.00061, 0.024760),
    "DIP": (0.904, 0.0315, 0.00042, 0.000418),
}
for _f in ("index", "middle", "ring", "pinky"):
    for _role, _g in _FINGER_ROLE_GAINS.items():
        HAND_GAINS.setdefault(f"{_f}_{_role}", _g)

# Arm rotor inertia / joint friction, from the legacy asset's authored
# `physxJoint:armature` / `jointFriction` (uniform across the 7 FR3 joints).
ARM_ARMATURE = 1.0
ARM_FRICTION = 0.2

# Joint effort/velocity limits are deliberately absent: the merged URDF's own
# values (hand 0.19-3.3 N*m, arm 87 N*m) are correct and match the legacy
# asset's `maxForce` exactly. Overriding them is what lets bad gains act.


def hand_joint_names(side: str = "right") -> list[str]:
    return [f"{side}_{s}" for s in HAND_JOINT_SUFFIXES]


def fingertip_body_names(side: str = "right") -> list[str]:
    return [f"{side}_{f}_fingertip" for f in FINGER_NAMES]


def elastomer_body_names(side: str = "right") -> list[str]:
    """The 5 VBTS elastomer pads — where contact force is read."""
    return [f"{side}_{f}_elastomer" for f in FINGER_NAMES]
