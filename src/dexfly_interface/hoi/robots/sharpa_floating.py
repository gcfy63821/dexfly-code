"""Floating-wrist Sharpa hand: the articulation System 0 actually acts on.

`HAND_S0_TODO` / v0.5 §1.1. 22 finger joints are the policy's action; the 6
wrist joints are driven externally and are context, never an output.

Built from `scripts/data/build_floating_hand_urdf.py`, which reuses the merged FR3
URDF's hand subtree verbatim -- same links, same joints, same declaration order
-- so the hand is the one every existing measurement was made on. Only the base
changes: `world -> pos_x,y,z -> rot_x,y,z -> hand_C_MC` instead of the FR3.

Gains
-----
Finger gains come from `HAND_GAINS`, the vendor calibration this repo already
uses, unchanged. They also match SPIDER's `gainprm` exactly (0/22 mismatches,
`scripts/data/audit_spider_sharpa.py`), so a SPIDER reference and this asset are
driven by the same actuator model.

The wrist gains are *not* calibrated against anything, and that is deliberate:
the wrist is a fixture here, not a subject. It is set stiff enough to follow a
commanded path so the hand meets the object where the reference says it will.
Any claim about wrist dynamics -- tracking error under load, acceleration
limits -- belongs to v0.5's W1/W2 with a real driver, not to these numbers.
"""

from __future__ import annotations

import math
import pathlib

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from ..assets import GENERATED_DIR, usd_cache_dir
from .constants import HAND_GAINS, HAND_INIT_JOINT_POS_DEG, hand_joint_names

__all__ = [
    "WRIST_JOINT_NAMES",
    "floating_hand_urdf",
    "hand_joint_limits",
    "sharpa_floating_cfg",
]

# SPIDER's wrist actuator order; `ctrl[:, :6]` maps onto this positionally.
WRIST_JOINT_NAMES = [
    "pos_x",
    "pos_y",
    "pos_z",
    "rot_x",
    "rot_y",
    "rot_z",
]

WRIST_STIFFNESS_LINEAR = 4000.0
WRIST_DAMPING_LINEAR = 200.0
WRIST_STIFFNESS_ANGULAR = 200.0
WRIST_DAMPING_ANGULAR = 20.0
WRIST_ARMATURE = 0.01
"""SPIDER's `<default><joint armature="0.01"/>`; the wrist joints inherit it."""


def wrist_joint_names(side: str = "right") -> list[str]:
    return [f"{side}_{name}" for name in WRIST_JOINT_NAMES]


def floating_hand_urdf(side: str = "right", capsules: bool = False) -> str:

    stem = f"{side}_sharpa_capsule" if capsules else f"{side}_sharpa_floating"
    path = GENERATED_DIR / f"{stem}.urdf"
    if not path.is_file():
        raise FileNotFoundError(
            f"Robot URDF missing: {path}. Set SHARPA_HOI_ASSET_ROOT to the staged asset directory."
            + ("  --spider-scene <a SPIDER scene.xml>" if capsules else "")
        )
    return str(path)


def spider_actuators(scene_xml: str, side: str = "right") -> dict[str, tuple[float, float, float]]:
    """`{joint: (stiffness, damping, effort_limit)}` read from a SPIDER scene.

    Read, not transcribed, so it cannot drift from the model that generated the
    references.

    MuJoCo writes a position servo as `gainprm="kp" biasprm="0 -kp -kv"`, so the
    damping is `biasprm[2]` -- and that is the term this project had never
    compared. An earlier audit checked `gainprm` alone and reported 0/22
    mismatches, which was true and also not the whole actuator: measured against
    `biasprm`, ALL 22 dampings differ from the vendor numbers in `HAND_GAINS`,
    by up to 41% (`pinky_CMC` 0.0278 against 0.0392).

    `forcerange` was likewise never carried over. SPIDER caps every finger at
    3 N.m and the two thumb CMC joints at 5; an `ImplicitActuatorCfg` with no
    `effort_limit` can push arbitrarily hard, which is not a gentler model but a
    different one -- fingers that cannot saturate close harder on the object.
    """
    import re

    text = pathlib.Path(scene_xml).read_text()
    out = {}
    pattern = (
        rf'<general name="{side}_(\w+)_ctrl" joint="{side}_(\w+)"[^>]*'
        r'forcerange="([-\d. ]+)" gainprm="([\d.]+)" biasprm="([-\d. ]+)"'
    )
    for m in re.finditer(pattern, text):
        joint = m.group(2)
        force = [float(x) for x in m.group(3).split()][1]
        kp = float(m.group(4))
        bias = [float(x) for x in m.group(5).split()]
        out[joint] = (kp, -bias[2] if len(bias) > 2 else 0.0, force)
    if len(out) != 22:
        raise ValueError(f"{scene_xml}: parsed {len(out)} finger actuators, expected 22")
    return out


def spider_wrist_actuators(scene_xml: str, side: str = "right") -> dict[str, tuple[float, float]]:
    """`{joint: (stiffness, damping)}` for the 6 wrist actuators, from the scene.

    These had been INVENTED. This module's docstring called the wrist "a fixture,
    tuned to follow rather than measured", which was honest about the numbers but
    wrong about what they only affect: 4000/200 linear and 200/20 angular against
    SPIDER's 5000/0 and 20/0 means the rotational stiffness was 10x too high.
    The wrist sets where the whole hand POINTS during the approach, so a stiffer
    one does not merely change wrist dynamics -- it changes which part of the
    hand arrives at the object.
    """
    import re

    text = pathlib.Path(scene_xml).read_text()
    out = {}
    for m in re.finditer(
        rf'<general name="{side}_((?:pos|rot)_[xyz])_position" joint="[^"]+"'
        r'[^>]*gainprm="([\d.]+)" biasprm="([-\d. ]+)"',
        text,
    ):
        bias = [float(x) for x in m.group(3).split()]
        out[m.group(1)] = (float(m.group(2)), -bias[2] if len(bias) > 2 else 0.0)
    if len(out) != 6:
        raise ValueError(f"{scene_xml}: parsed {len(out)} wrist actuators, expected 6")
    return out


def hand_joint_limits(side: str = "right") -> dict[str, tuple[float, float]]:
    """`{joint_name: (lower, upper)}` for the 22 finger joints, read from the URDF.

    Read rather than hardcoded so it cannot drift from the asset the policy
    actually acts on. Used to map a `[-1, 1]` action onto each joint's travel,
    which is what this repo's `ArmDeltaHandPositionAction` already does and what
    the hand-local action term did NOT do: it emitted raw radians from a network
    initialised near zero, so reaching a reference whose targets sit 0.380 rad
    from zero on average required learning a 22-component bias first.
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(floating_hand_urdf(side)).getroot()
    limits = {}
    wanted = set(hand_joint_names(side))
    for joint in root.findall("joint"):
        name = joint.get("name")
        limit = joint.find("limit")
        if name in wanted and limit is not None:
            limits[name] = (float(limit.get("lower")), float(limit.get("upper")))
    missing = sorted(wanted - set(limits))
    if missing:
        raise ValueError(f"{floating_hand_urdf(side)} has no limits for {missing}")
    return limits


def _spider_scene(side: str) -> str | None:
    """Any SPIDER scene.xml for this side; they share one actuator block."""
    import os

    root = pathlib.Path(os.environ.get("SPIDER_SCENE_ROOT", "/data/spider_sharpa/processed"))
    found = sorted(root.glob(f"*/sharpa/{side}/*/scene.xml"))
    return str(found[0]) if found else None


def sharpa_floating_cfg(
    side: str = "right",
    match_spider: bool = True,
    match_spider_wrist: bool = False,
    spider_colliders: bool = False,
    collider: str = "convex_hull",
) -> ArticulationCfg:
    # `collider` is the HAND's collision approximation. `convex_hull`, which is
    # what the VENDOR'S OWN USD uses: its 26 colliders all carry
    # `physics:approximation = "convexHull"`
    # (`sharpa_tac_rl/assets/sharpa_ha4/SharpaWave_URDF_XML_USD_V3.0.3`).
    #
    # It was briefly switched to `convex_decomposition` on the reasoning that a
    # hull of a concave link is fatter than the link and bulges into the thumb's
    # path. That reasoning is retracted: the palm/thumb-metacarpal pair presses
    # at 276.63 N here because our pipeline has NO contact exclusions, not
    # because the hull is too fat. The vendor filters exactly that pair.
    #
    # URDF cannot express contact exclusions -- the vendor URDF carries none
    # while its MuJoCo XML carries 28 `<exclude>` and its USD 9 filtered pairs
    # -- so every one of them was dropped at the first step of
    # vendor URDF -> merged URDF -> floating URDF -> USD. PhysX then
    # auto-filters parent/child only, which leaves grandparent/grandchild pairs
    # like palm <-> thumb_MC colliding. The fix is the exclusions, not the
    # approximation.
    #
    # `spider_colliders=True` is measured and rejected -- do not enable it.
    # Capsules halve the reproduction rate (272/1016 -> 130/1016 open-loop on
    # hot3d_v2) because they halve the grip along with the self-contact. The
    # parameter exists only so that comparison stays reproducible. See
    # `hand_local_env_cfg.SPIDER_COLLIDERS` for the full table.
    """Articulation with 6 wrist + 22 finger joints, wrist driven externally.

    `match_spider` takes the FINGER actuator parameters from a SPIDER scene
    instead of `HAND_GAINS`. They agree on stiffness to 0.1% but not on damping
    (all 22 differ, up to 41%), and `HAND_GAINS` carries no effort limit at all
    while SPIDER caps every finger at 3 N.m and the thumb CMC pair at 5. On by
    default: it is the same model the references came from, and it measurably
    changed nothing in replay (within noise on all five sequences).

    `match_spider_wrist` is OFF by default, and the reason is uncomfortable
    enough to state plainly. Open-loop replay of five references, peak lift as a
    fraction of each reference's own:

        wrist gains        [0]    [1]    [2]    [3]    [4]    mean
        tuned (default)    106%    28%    18%     3%    98%    51%
        SPIDER's            23%    68%    21%     3%     3%    24%
        SPIDER's + armature 59%    80%     8%    11%    53%    42%

    No setting replays all five, and the DEFAULT -- the one that replays [0] and
    [4] -- is not SPIDER's. So the P1 result (episode [0] at 106% open-loop, and
    a policy learning it to 34.19 cm) holds under wrist gains chosen here to
    follow a path, not under the wrist model that produced the reference. This
    module used to say the wrist was "a fixture, tuned to follow rather than
    measured", which was honest about the numbers and too narrow about the
    risk: it framed the exposure as being about claims on wrist DYNAMICS, when
    in fact the wrist decides where the hand points during the approach and so
    sets the lift number itself.

    The remaining gap is structural rather than a gain to tune: SPIDER's wrist
    is a MuJoCo chain with `armature="0.01"` and the hand's own inertia, ours is
    six 1e-6 kg links in PhysX. Copying gains across without the rest is mixing
    two models, which is what the middle row above measures.
    """
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")

    # `spider_colliders` swaps the 26 mesh convex hulls for SPIDER's own 23
    # primitives (1 palm box, 2 wrist spheres, 20 finger capsules). It is the
    # last of the three asset differences and the one behind a systemic
    # artifact: replaying the reference's frame-0 hand pose, more than half the
    # objects leave the first step above twice free-fall speed because that pose
    # is legal in SPIDER's thinner geometry and overlapping in ours.
    #
    # It has a cost worth stating: SPIDER puts no collider on the elastomer
    # pads, so pad-mounted tactile sensors read zero under this model. The
    # capsules sit on the DISTAL PHALANGES instead, which is roughly where the
    # pads are, so contact sensing moves to the `*_DP` links.
    scene = _spider_scene(side) if match_spider else None
    spider = spider_actuators(scene, side) if scene else None
    wrist = spider_wrist_actuators(scene, side) if (scene and match_spider_wrist) else None

    joint_pos = {f"{side}_{name}": 0.0 for name in WRIST_JOINT_NAMES}
    joint_pos.update(
        {f"{side}_{name}": math.radians(deg) for name, deg in HAND_INIT_JOINT_POS_DEG.items()}
    )

    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=floating_hand_urdf(side, capsules=spider_colliders),
            # The cache key MUST carry the collider type. Without it a switch
            # from convex_hull to convex_decomposition silently reuses the hull
            # USD and the change has no effect and no error.
            usd_dir=usd_cache_dir(
                f"{side}_capsule" if spider_colliders else f"{side}_floating_{collider}"
            ),
            # SPIDER's finger geoms are capsules; URDF has no capsule, so the
            # builder writes cylinders of the same radius and length and the
            # importer restores the rounded ends.
            replace_cylinders_with_capsules=spider_colliders,
            # The 6-DoF chain is the articulation root; it is bolted to the world
            # and the wrist joints provide the motion, exactly as SPIDER does it.
            fix_base=True,
            # MUST stay False, for the same reason as the FR3 asset: merging
            # fixed joints deletes the elastomer pads (the tactile sensors' prims)
            # and the fingertips.
            merge_fixed_joints=False,
            collider_type=collider,
            self_collision=True,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                target_type="position",
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=0.0, damping=0.0
                ),
            ),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                linear_damping=0.1,
                angular_damping=0.1,
                max_linear_velocity=1000.0,
                max_angular_velocity=64 / math.pi * 180.0,
                max_depenetration_velocity=1000.0,
                max_contact_impulse=1e32,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.0005,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True, contact_offset=0.002, rest_offset=0.0
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=joint_pos),
        actuators={
            # Wrist: a fixture, tuned to follow rather than measured. See module docstring.
            "wrist_linear": ImplicitActuatorCfg(
                joint_names_expr=[f"{side}_pos_[xyz]"],
                stiffness=(wrist["pos_x"][0] if wrist else WRIST_STIFFNESS_LINEAR),
                damping=(wrist["pos_x"][1] if wrist else WRIST_DAMPING_LINEAR),
                # SPIDER's `<default><joint armature="0.01"/>`, which the wrist
                # joints never override. Copying its gains WITHOUT this is not
                # matching the model, it is mixing two: SPIDER runs kv = 0 on
                # both wrist groups and stays stable because of the armature,
                # while our chain carries 1e-6 inertia links and nothing else.
                armature=(WRIST_ARMATURE if wrist else None),
            ),
            "wrist_angular": ImplicitActuatorCfg(
                joint_names_expr=[f"{side}_rot_[xyz]"],
                stiffness=(wrist["rot_x"][0] if wrist else WRIST_STIFFNESS_ANGULAR),
                damping=(wrist["rot_x"][1] if wrist else WRIST_DAMPING_ANGULAR),
                armature=(WRIST_ARMATURE if wrist else None),
            ),
            # Fingers: the vendor calibration, unchanged, and the same numbers
            # SPIDER's model uses.
            #
            # Named explicitly, NOT `f"{side}_.*"`. That regex also matches the
            # six wrist joints, and because this group is declared last it
            # claimed them -- while `HAND_GAINS` has no entry for `right_pos_x`,
            # so the wrist ended up with no stiffness at all and fell to its
            # travel limit. Measured: hand root at z = -1.0 (the prismatic lower
            # bound) while the commanded z was -0.19, fingertips 114 cm from the
            # object, and contact exactly zero on every step of an open-loop
            # replay that should have lifted 33 cm.
            #
            # Actuator groups partition the joints, so an overlapping regex does
            # not error -- it silently reassigns.
            "hand_joints": ImplicitActuatorCfg(
                joint_names_expr=[f"{side}_{k}" for k in HAND_GAINS],
                stiffness={
                    f"{side}_{k}": (spider[k][0] if spider else v[0]) for k, v in HAND_GAINS.items()
                },
                damping={
                    f"{side}_{k}": (spider[k][1] if spider else v[1]) for k, v in HAND_GAINS.items()
                },
                # SPIDER's `forcerange`. Left unset, a finger can push
                # arbitrarily hard -- not a gentler model, a different one.
                effort_limit=(
                    {f"{side}_{k}": spider[k][2] for k in HAND_GAINS} if spider else None
                ),
                armature={f"{side}_{k}": v[2] for k, v in HAND_GAINS.items()},
                friction={f"{side}_{k}": v[3] for k, v in HAND_GAINS.items()},
            ),
        },
    )
