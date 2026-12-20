"""Hand-local Sharpa task: 22-D finger action, wrist driven externally.

`HAND_S0_TODO` P1 / v0.5 §4.1 (Stage A). One SPIDER trajectory, one object, the
wrist played back through its actuators, and PPO on the fingers alone.

What this environment is, precisely
-----------------------------------
* **Action**: 22 finger joint position targets. Nothing else. The 6 wrist joints
  exist in the articulation but are driven by `SpiderReferenceCommand`, so they
  are context and never a policy output (v0.5 §1.1).
* **Object**: SPIDER's own convex decomposition at SPIDER's own density, so the
  contact geometry and mass match the run that produced the reference.
* **Support**: a thin plate at `right_plate_top_world_z` from `task_info.json`.
  dexycb_lifted has no table -- the object rests on a small plate and is lifted
  from it.

What it is NOT
--------------
Not a tabletop pickup. Not evidence about the FR3: this asset has a floating
wrist with no arm reachability, no arm-table collision and no arm joint limits.
Both limits are v0.5's W3/W4, and nothing measured here transfers without
re-checking.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from dexfly_interface.hoi.robots.constants import HAND_JOINT_SUFFIXES
from dexfly_interface.hoi.robots.sharpa_floating import (
    hand_joint_limits,
    sharpa_floating_cfg,
)

from . import mdp
from .mdp.commands import SpiderReferenceCommandCfg

SIDE = "right"
DATA_ROOT = os.environ.get("SHARPA_DATA_ROOT", "/data/spider_sharpa")
TACTILE_SENSORS = [f"tactile_{f}" for f in ("thumb", "index", "middle", "ring", "pinky")]

# The links that actually carry this reference's grasp, measured with
# single-body object-filtered sensors over an open-loop replay:
#
#   thumb_elastomer  31.4 N  43/52 steps   <- the ONLY one with a tactile pad
#   middle_MP        24.9 N  35/52
#   index_PP         14.3 N  23/52
#   pinky_DP         12.1 N  31/52
#   thumb_DP          7.1 N  31/52
#   hand_C_MC         0.0 N   0/52         <- palm never touches the object
#
# The pads sit on the DISTAL phalanges; the reference wraps the can so the load
# lands on a middle and a proximal phalanx instead. Not a physics bug -- sensor
# coverage. Disabling self-collision changes it barely at all (ring_elastomer
# gains 2.4 N for 7 steps, everything else within noise), so the 102 N on the
# palm and 62 N on thumb_MC seen in an unfiltered probe were pure self-contact.
#
# Consequence: `contact_engagement(required=2)` over the pads alone is ~0 for the
# whole episode. In the box runs that term rose (0.05 -> 0.25) BEFORE `lift` did
# and was the stepping stone to the grasp; on the real can the policy converged
# to the tracking-only optimum (error_hand_q 0.096 rad, the best of any run) and
# never lifted -- 0.5 cm against the 35.15 cm the same env replays open-loop.
# EVERY link with collision geometry, all 26. Not a curated subset.
#
# A curated 12-link set shipped a dataset row reading "lifted 126% of the
# reference, 0.0 N on every link" -- three trajectories did. They were not
# contact-free; they were carried by links nobody was measuring (the palm,
# `thumb_PP`, `ring_PP`, the distal phalanges, the MCP shells). For a force
# dataset "0 N" has to mean no contact, never "not instrumented", so the set is
# defined by what can touch rather than by what was seen touching.
CONTACT_BODIES = (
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
GRASP_SENSORS = [f"grasp_{b}" for b in CONTACT_BODIES]
HAND_JOINT_ORDER = tuple(HAND_JOINT_SUFFIXES)

SPIDER_COLLIDERS = False
"""Never use SPIDER's capsule primitives. Mesh convex hulls, always.

NOT an environment toggle. It used to read `SHARPA_SPIDER_COLLIDERS` while the
comparison was unmeasured; the comparison has been made and capsules lose badly,
so the decision is in the code rather than one `export` away from being undone.

Open-loop over ALL 1016 hot3d_v2 references, everything else identical:

                >=80%          self-contact      object contact   object force
    hulls       272/1016 27%   4094 steps/57 N   8176 steps       122528 N
    capsules    130/1016 13%    570 steps/32 N   4431 steps        58886 N
                                                 plate 481 -> 1395 steps

Capsules remove 86% of the hand's self-contact and halve the reproduction rate,
because they also halve the grip: object contact drops 8176 -> 4431 link-steps
and 122528 -> 58886 N, while contact with the plate nearly triples. Fat
colliders touch more of everything.

This retired a mechanism story that fit beautifully. Adjacent proximal phalanges
press each other at 57 N and the thumb metacarpal presses the palm at 276 N,
both ABOVE the 40 N a successful grasp applies to the object, and finger-pad
contact is exactly zero -- which looks like fingers jammed at the base, unable
to reach the object. The direction was backwards. A mechanism that explains the
observation and matches where the forces act can still be the wrong cause.

So the 57 N and the 276 N are not defects to fix. The capsule plumbing in
`sharpa_floating_cfg(spider_colliders=...)` is kept only so the comparison can
be reproduced, which now takes a code edit instead of an environment variable."""

OBJECT_IN_HAND_REWARD = bool(int(os.environ.get("SHARPA_OBJ_IN_HAND", "1")))
"""P5 fix 2: score the object's pose relative to the wrist.

ON by default since 2026-10-04, when it was measured. Set `SHARPA_OBJ_IN_HAND=0`
to recover the earlier configuration. Per-episode over 58 rollout references,
each policy at its rule-selected checkpoint:

                     nominal       lag 3 (100 ms)   finger tracking
    gen-1            51/58  88%    33/58  57%       0.104
    + wrist random   52/58  90%    42/58  72%       0.112
    + this term      56/58  97%    48/58  83%       0.137

It trades finger-angle tracking for the task, which is what it is for. See
`mdp.rewards.object_pose_in_hand_tracking` for why the finger-angle metric
cannot see wrist compensation at all, and for the replay calibration of `std`."""

WRIST_RANDOMIZATION = bool(int(os.environ.get("SHARPA_WRIST_RANDOM", "1")))
"""P5: randomise the wrist's lag and jitter during training.

ON by default since 2026-10-04. It was off while the nominal cost was unknown;
that cost has now been measured and is not a cost -- 52/58 against the perfect
wrist where the unperturbed baseline got 51/58, and 42/58 against 33/58 at
100 ms of lag. Set `SHARPA_WRIST_RANDOM=0` to recover the earlier runs."""

DOMAIN_RANDOMIZATION = False
"""P4: train under perturbations so the policy sees states off the demonstration.

Ranges are set from the P3 policy's measured zero-shot sensitivity (it saw none
of this), widest where it was weakest:

    perturbation        >=80%   mean lift
    none                18/18       98%
    object yaw +-15deg  18/18       96%
    mass x1.5           18/18       97%
    friction 0.6        16/18       90%
    object pos +-1cm    15/18       93%
    object pos +-2cm    13/18       86%
"""

SPARSE_COMMAND = True
"""P3: the actor sees a sparse command instead of the dense reference.

False reproduces Stage A/P2 -- actor gets the full 22-D reference pose and
command every step, which makes "can it do the task" and "can it copy a
trajectory" the same experiment. True removes both from the actor and leaves
them in the critic and the reward, so the actor has only state plus
`phase` (4) + `q_seed` (22) + `goal_height` (1).

The P2 baseline to compare against, same 18 references, 3000 iterations:
18/18 at >=80%, mean lift 99%, mean finger error 0.143 rad."""
HAND_ACTION_JOINTS = [f"{SIDE}_{n}" for n in HAND_JOINT_ORDER]


def _normalised_action_affine() -> tuple[dict[str, float], dict[str, float]]:
    """Per-joint `scale`/`offset` mapping a `[-1, 1]` action onto joint travel.

    `processed = raw * scale + offset`, so `scale = (hi-lo)/2` and
    `offset = (hi+lo)/2` put -1 at the lower limit and +1 at the upper one.

    Without this the term ran `scale=1.0, offset=0.0`, i.e. the network's raw
    output WAS the target in radians while its initial output is ~0. The SPIDER
    reference sits 0.380 rad from zero on average and 0.411 rad from the joint
    midpoints, so the policy had to learn a 22-component bias before any
    tracking signal appeared; mapped onto the limits the same reference spans
    exactly -1.00 .. +1.00. The repo's own `ArmDeltaHandPositionAction` already
    maps [-1, 1] onto the soft limits -- this term simply did not.

    The limits are the URDF's, which Isaac Lab also uses as the soft limits at
    the default `soft_joint_pos_limit_factor = 1.0`.
    """
    limits = hand_joint_limits(SIDE)
    scale = {n: (hi - lo) / 2.0 for n, (lo, hi) in limits.items()}
    offset = {n: (hi + lo) / 2.0 for n, (lo, hi) in limits.items()}
    return scale, offset


HAND_ACTION_SCALE, HAND_ACTION_OFFSET = _normalised_action_affine()

# Fallback plate height, used only when task_info.json is unavailable. The real
# value is per-sequence and read from the file.
DEFAULT_PLATE_TOP_Z = 0.01


N_EPISODES = int(os.environ.get("SHARPA_N_EPISODES", "89"))
"""Sequences to train on. 1 is v0.5 Stage A (P1, passing).

Overridable, because it is a silent cap. An open-loop survey of a new source
reads this same number: run it on hot3d_v2's 1016 sequences and without an
override it surveys the first 89 and reports the answer as that source's
reproduction rate, with nothing in the output saying so. Set
`SHARPA_N_EPISODES` to the source's full count when surveying.

`audit/replay_survey_dexycb.json`, measured over ALL 259 dexycb_lifted sequences
(2026-09-30): 99 reproduce at >=80% of their own reference lift, 32 land between
40 and 80, 128 below. Mean 49%. The first 40 gave 45%, so that sample was mildly
optimistic; the real rate at this gate is 38%.

All 20 object classes are MIXED -- not one passes entirely and not one fails
entirely -- so with 259 sequences it is settled that the failure is per
trajectory, not per object. The rate does vary by class (cracker_box 2/11,
tomato_soup_can 10/16), but no class is all-or-nothing.

Historical detail, from the first five sequences:

    [0] 002_master_chef_can_...141754    35.19 / 33.32 cm  (106%)
    [1] 002_master_chef_can_...141841     8.27 / 29.47 cm  ( 28%)  fails
    [2] 003_cracker_box_...142211         6.06 / 33.63 cm  ( 18%)  fails
    [3] 004_sugar_box_...142513           0.71 / 27.49 cm  (  3%)  fails
    [4] 004_sugar_box_...142551          27.03 / 27.49 cm  ( 98%)

Two of five reproduce; three do not, and it does not track the object class --
the two master_chef_can sequences are 106% and 28%, the two sugar_box are 3% and
98%. Training on all five would score the policy against three references this
simulator cannot physically reproduce. The aggregate (37%) hides this entirely:
it cannot distinguish five references at 37% from two that work and three that
do not, which is why the gate reports per episode.

SPIDER reproduces all five itself -- `success=1, lifted=1, tracked=1,
data_weak=0` with `final_err` 0.005-0.007 m on every one -- so the failures are
ours, not weak data.

All three diverge at steps 24-30, the closure/lift-off transition, and the
failure is in the grasp rather than the carry: [1] reaches 9.1 cm and drops it,
[2] reaches 6.6 cm then knocks it off the plate (-6.4 cm), [3] never lifts at
all. Contact link-steps over steps 18-40 separate them cleanly -- 101.5 and 71.0
for the two that work, 31-37.5 for the three that do not -- and [3] has EXACTLY
ZERO thumb contact, so it has no opposition at any point.

The two that work do not share a contact set ([0] is thumb + index_PP +
middle_MP + pinky_DP, [4] is thumb + middle + ring + pinky pads), so there is no
one correct grasp; what separates them is how much contact is sustained.

Leading hypothesis for the next step: SPIDER's finger colliders are CAPSULES and
its elastomer geoms carry `contype="0"`, i.e. the pads never collide. Ours are
convex hulls of the meshes WITH the pads, which measured 3.36 mm (thumb) and
4.04 mm (fingers) of forward extent. Fingers that are ~4 mm thick early close on
the object sooner and can push it out of the thumb's reach -- which is exactly
[3]'s signature, every finger but the thumb in contact. Disabling pad collision
is the falsifying test; it is a diagnostic only, since the pads are also the
tactile surface."""


REPLAYABLE_ONLY = True
"""Keep only the references this simulator actually reproduces open-loop.

`audit/replay_survey_dexycb.json`, measured over all 40 dexycb sequences: 18
reproduce at >=80% of their own reference lift, 3 land between 40 and 80, and 19
below. Mean 51%.

It does not sort by object class -- bowl [22] replays at 101% and bowl [23] at
0%, foam_brick [34] at 98% against [33] 4% and [35] 2%, tuna_fish_can [11] at
99% against [10] 6%. So this is per trajectory, not "objects we cannot model".

Training on a reference the simulator cannot reproduce scores the policy against
something unreachable, so the set is filtered. The 45% reproduction rate is a
measured property of this port and belongs in any result that uses it, not in a
footnote -- and it is measured under the TUNED wrist gains, which are not
SPIDER's (see `sharpa_floating_cfg`)."""


_REPLAY_SURVEYED = ("dexycb_lifted", "oakink_lifted", "hrdexdb_24f", "dexycb_fixed", "hot3d_v2")
"""Sources with a survey file. A re-grounded source needs none: its target IS
what this simulator produced, so every reference reproduces by construction
-- which the replay gate is run to confirm rather than assume."""
"""Sources with a `audit/replay_survey_<source>.json`. Others are unfiltered."""


def _replayable(sources=("dexycb_lifted",)) -> set[str] | None:
    import json

    # Search upward rather than counting `parents[n]`: this file sits six
    # levels below the repo root and an off-by-one silently returns None,
    # i.e. "no filter", which is the wrong direction to fail in.
    root = None
    for d in Path(__file__).resolve().parents:
        if (d / "audit").is_dir():
            root = d / "audit"
            break
    # Keyed by (source, name), not by name. A derived source reuses the original
    # sequence names -- `dexycb_fixed` holds offset-corrected versions of
    # `dexycb_lifted` sequences -- so a union of bare names lets a reference that
    # only passes AFTER correction pull its uncorrected twin into the set too.
    # That is the same contamination as before, and the count gave it away: 115
    # references where 57 + 32 was expected.
    keep: set[tuple[str, str]] = set()
    for src in sources:
        name = (
            "replay_survey_dexycb.json" if src == "dexycb_lifted" else f"replay_survey_{src}.json"
        )
        survey = (root / name) if root else None
        if survey is None or not survey.is_file():
            raise FileNotFoundError(
                f"{name} not found for source {src!r}. Build it with the "
                f"open-loop survey before training on that source."
            )
        data = json.loads(survey.read_text())
        keep |= {(src, r["sequence"]) for r in data["sequences"] if r["frac"] >= 100 * data["gate"]}
    return keep


def _unused_legacy_replayable() -> set[str] | None:
    import json

    survey = None
    if survey is None:
        raise FileNotFoundError(
            "audit/replay_survey_dexycb.json not found. It records which "
            "references this simulator reproduces; without it there is no way "
            "to avoid training against unreachable ones. Rebuild it with the "
            "open-loop survey, or set REPLAYABLE_ONLY = False deliberately."
        )
    data = json.loads(survey.read_text())
    return {r["sequence"] for r in data["sequences"] if r["frac"] >= 100 * data["gate"]}


def _sequences() -> list[Path]:
    """The sequences, in the SAME order the command term resolves them.

    Both this and `SpiderReferenceCommand._resolve_sequences` go through
    `find_sequences`, which sorts, so episode k and asset k are the same
    sequence. That correspondence is checked at runtime rather than trusted --
    see `verify_object_assignment`.
    """
    from dexfly_interface.hoi.data import find_sequences

    mixed = os.environ.get("SHARPA_MIXED_REFERENCE_FILE")
    if mixed:
        return [Path(p) for p in json.loads(Path(mixed).read_text())]

    # Explicit ordered selection for training/evaluation. Both scene and
    # command consume this list; substring filters cannot specify exact splits.
    selection = os.environ.get("SHARPA_SEQUENCE_FILE")
    if selection:
        entries = json.loads(Path(selection).read_text())
        if not isinstance(entries, list) or not entries or len(set(entries)) != len(entries):
            raise ValueError(
                "SHARPA_SEQUENCE_FILE must contain a nonempty list of unique source/sequence keys"
            )
        paths = []
        for key in entries:
            parts = key.split("/")
            if len(parts) != 2 or any(p in ("", ".", "..") for p in parts):
                raise ValueError(f"invalid source/sequence key: {key!r}")
            source, name = parts
            path = Path(DATA_ROOT) / "processed" / source / "sharpa" / SIDE / name
            if not (path / "task_info.json").is_file():
                raise FileNotFoundError(path / "task_info.json")
            paths.append(path)
        return paths

    # `SHARPA_SOURCE` points the whole pipeline at another source directory,
    # e.g. `rollout_refs` (policy rollouts rewritten in SPIDER's layout). The
    # replayable filter is keyed on dexycb sequence names and is skipped for
    # any other source -- those references are feasible by construction, so
    # there is nothing to filter.
    # Comma-separated, so several sources can be pooled: the replayable subsets
    # of dexycb and oakink together are 141 references where dexycb alone is 99.
    sources = [x for x in os.environ.get("SHARPA_SOURCE", "dexycb_lifted").split(",") if x]
    found = [
        (src, p)
        for src in sources
        for p in find_sequences(DATA_ROOT, src, SIDE)
        if (p / "task_info.json").is_file()
    ]
    derived = any(s not in _REPLAY_SURVEYED for s in sources)
    keep = _replayable(sources) if (REPLAYABLE_ONLY and not derived) else None
    if keep is not None:
        found = [p for src, p in found if (src, p.name) in keep]
    else:
        found = [p for _, p in found]

    # `SHARPA_ONLY_SEQUENCES=substr,substr` restricts the set without editing
    # code, so a subset experiment cannot drift from the main configuration.
    only = os.environ.get("SHARPA_ONLY_SEQUENCES", "").strip()
    if only:
        pats = [x for x in only.split(",") if x]
        found = [p for p in found if any(x in p.name for x in pats)]
        if not found:
            raise ValueError(f"SHARPA_ONLY_SEQUENCES={only!r} matched no sequence")
        return found

    return found[:N_EPISODES]


def _first_sequence() -> Path | None:
    seqs = _sequences()
    return seqs[0] if seqs else None


def _plate_top_z() -> float:
    seq = _first_sequence()
    if seq is None:
        return DEFAULT_PLATE_TOP_Z
    if seq.is_file():
        return float(json.loads(seq.read_text())["ground_height_m"])
    info = json.loads((seq / "task_info.json").read_text())
    return float(info.get(f"{SIDE}_plate_top_world_z", DEFAULT_PLATE_TOP_Z))


def _object_usd(seq: Path) -> Path:
    info = json.loads((seq / "task_info.json").read_text())
    usd = Path(DATA_ROOT) / "usd" / f"{info['task']}.usd"
    if not usd.is_file():
        raise FileNotFoundError(
            f"{usd} not built. Run:\n"
            f"    python scripts/data/convert_spider_objects.py --root {DATA_ROOT} --max 40"
        )
    return usd


def episode_key(episode) -> str:
    """`"<source>/<sequence>"` -- unique where the bare name is not.

    A derived source reuses the original sequence names: `dexycb_fixed` holds
    offset-corrected versions of `dexycb_lifted` sequences. Keying anything by
    the bare name then silently collides. It did: a contact-target recording over
    89 pooled references wrote 80 entries, so nine references ended up carrying
    another reference's contact pattern, with nothing raised.
    """
    return f"{episode.source}/{episode.sequence}"


def _task_of(key: str) -> str:
    """The OBJECT task a sequence uses, which is not always its own name.

    A derived source -- rollouts rewritten as references, say -- is named after
    the rollout (`<reference>__r0123`) while its object is the source
    reference's, reached through a symlinked `task_info.json`. Reading the
    `task` field works for both, where assuming name == task works only for the
    original sources.
    """
    source, _, name = key.rpartition("/")
    pattern = (
        f"processed/{source}/sharpa/{SIDE}/{name}/task_info.json"
        if source
        else f"processed/*/sharpa/{SIDE}/{name}/task_info.json"
    )
    for seq in Path(DATA_ROOT).glob(pattern):
        return json.loads(seq.read_text())["task"]
    return name


def _masses_for(names: list[str]) -> list[float]:
    """Object mass per sequence name, from the USD manifest."""
    # Every source's manifest, not just dexycb's. `convert_spider_objects.py`
    # writes one file per source, so reading a single one silently fails the
    # moment a second source is used.
    by_task = {}
    for path in sorted((Path(DATA_ROOT) / "usd").glob("*_objects.json")):
        for r in json.loads(path.read_text()):
            by_task[r["task"]] = r["mass_kg"]
    tasks = [_task_of(n) for n in names]
    missing = [t for t in tasks if t not in by_task]
    if missing:
        raise KeyError(
            f"no manifest entry for {missing[:3]}; rebuild with "
            f"scripts/data/convert_spider_objects.py --max 259"
        )
    return [float(by_task[t]) for t in tasks]


def expected_masses() -> list[float]:
    """Per-episode object mass, the fingerprint `verify_object_assignment` uses.

    Every sequence carries its OWN reconstruction of its object, so even two
    `002_master_chef_can` sequences differ -- 834 g at 0.108x0.105x0.143 m
    against 843 g at 0.102x0.105x0.154 m. There is no "same object, several
    trajectories" shortcut; each episode needs its own asset.
    """
    return _masses_for([p.name for p in _sequences()])


def spawn_native_object(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Normalize a single-link native USD to the same rigid root as SPIDER.

    Collision meshes and authored local transforms are retained verbatim.
    """
    from pxr import PhysxSchema, Usd, UsdPhysics

    spawn = (
        sim_utils.spawn_from_urdf
        if isinstance(cfg, sim_utils.UrdfFileCfg)
        else sim_utils.spawn_from_usd
    )
    prim = spawn(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    source = getattr(cfg, "native_source_asset", None)
    if source is None:
        source = cfg.asset_path if isinstance(cfg, sim_utils.UrdfFileCfg) else cfg.usd_path
    prim.SetCustomDataByKey("source_object_asset", str(Path(source).resolve()))
    bodies = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(bodies) != 1:
        raise ValueError(f"{prim_path}: expected single rigid object, found {len(bodies)}")
    body = bodies[0]
    if body != prim:
        body.RemoveAPI(UsdPhysics.RigidBodyAPI)
        body.RemoveAPI(UsdPhysics.MassAPI)
        UsdPhysics.RigidBodyAPI.Apply(prim).CreateRigidBodyEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(cfg.mass_props.mass)
        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateMaxDepenetrationVelocityAttr(1.0)
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
    return prim


def _object_cfg() -> RigidObjectCfg:
    """SPIDER's own object: its convex decomposition, at its own mass.

    Built by `scripts/data/convert_spider_objects.py`. Until this existed the scene
    spawned a 0.100 x 0.100 x 0.140 m CUBOID carrying the can's mass and
    bounding box -- the comment next to it said the real geometry was "resolved
    per sequence in `_make_env`", and no such function was ever written. Every
    number measured before this (open-loop lift, the frozen-finger control, the
    in-hand error and the friction comparison) was taken on that box.
    """
    seqs = _sequences()
    if not seqs:
        raise FileNotFoundError(
            f"no SPIDER sequence with task_info under {DATA_ROOT}. "
            f"Note that `dl_spider.py` fetches trajectories only -- the object "
            f"meshes and task_info come from `dl_assets.py`."
        )

    rigid = sim_utils.RigidBodyPropertiesCfg(
        disable_gravity=False,
        # Without a cap, PhysX resolves a spawn-time overlap by LAUNCHING the
        # object. Four of 99 references did exactly that: object z went
        # 0.161 -> 0.258 -> 0.345 -> 0.420 in consecutive steps, decelerating
        # like a projectile, with 0.000 N on all 26 instrumented links -- and
        # the export labelled one of them "dynamically feasible, lifted 153%".
        # The overlap is ours: the reset writes the reference's frame-0 hand
        # pose, and our colliders are convex hulls INCLUDING the elastomer pads
        # (3.36-4.04 mm of forward extent) where SPIDER's are capsules with
        # non-colliding pads. 1 m/s lets the overlap resolve without ejection.
        #
        # THIS PARAMETER MOVES THE HEADLINE NUMBER, which is why the number is
        # not yet trustworthy. Over the 99 replayable references:
        #
        #   cap        feasible   zero-force artifacts   peak force
        #   1.0 m/s      38/99            1                 296 N
        #   5.0 m/s      89/99            4                 941 N
        #   uncapped     89/99            4                 361 N
        #
        # Monotone, no plateau. The reproduction rate reported elsewhere (99 of
        # 259 dexycb references at >=80%) was measured UNCAPPED and is inflated
        # by ejection to an unknown degree. Joint-space tracking is unaffected --
        # it does not depend on whether the object was launched.
        #
        # Tuning this is choosing between "ejected" and "stuck". The fix is to
        # remove the spawn overlap and to report each trajectory's initial
        # penetration depth as a data-quality label, which is a measurable fact
        # rather than a solver knob.
        max_depenetration_velocity=1.0,
    )
    if seqs[0].is_file():
        assets = []
        converted_path = os.environ.get("SHARPA_PRECONVERTED_OBJECTS")
        converted = json.loads(Path(converted_path).read_text()) if converted_path else {}
        for path in seqs:
            record = json.loads(path.read_text())
            if record["kind"] == "free_hand":
                assets.append(
                    sim_utils.SphereCfg(
                        radius=0.001,
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
                        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                        mass_props=sim_utils.MassPropertiesCfg(mass=record["mass_kg"]),
                        activate_contact_sensors=True,
                    )
                )
            else:
                if "object_usd" in record:
                    asset = sim_utils.UsdFileCfg(
                        usd_path=record["object_usd"],
                        activate_contact_sensors=True,
                        rigid_props=rigid,
                        mass_props=sim_utils.MassPropertiesCfg(mass=record["mass_kg"]),
                    )
                else:
                    from dexfly_interface.hoi.objects import object_spawn_cfg

                    original = record["object_urdf"]
                    resource = converted.get(original, original)
                    asset = object_spawn_cfg(resource, mass=record["mass_kg"])
                    if resource != original:
                        asset.native_source_asset = original
                    asset.rigid_props = rigid
                    if isinstance(asset, sim_utils.UrdfFileCfg):
                        conversion_root = Path(
                            os.environ.get(
                                "SHARPA_OBJECT_CONVERSION_ROOT",
                                str(path.parent.parent / "object_usd"),
                            )
                        )
                        asset.usd_dir = str((conversion_root / record["object_model_id"]).resolve())
                if record["kind"] == "quick_hoi":
                    asset.func = spawn_native_object
                assets.append(asset)
    else:
        assets = [
            sim_utils.UsdFileCfg(
                usd_path=str(_object_usd(s)), activate_contact_sensors=True, rigid_props=rigid
            )
            for s in seqs
        ]
    if len(assets) == 1:
        spawn = assets[0]
    else:
        # `random_choice=False` assigns `proto_prim_paths[index % n]` where
        # `index` enumerates the prim paths that `find_matching_prim_paths`
        # returns. Whether that enumeration is numeric or lexicographic in the
        # env id decides whether asset k lands on env k -- and a lexicographic
        # order would put asset 2 on env 10 while the command term gives env 10
        # episode 10 % n. Nothing would error; the policy would simply be shown
        # one object and rewarded against another's trajectory.
        #
        # So it is CHECKED, not assumed: `verify_object_assignment` compares
        # each env's simulated mass against its episode's manifest mass.
        spawn = sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=assets,
            random_choice=False,
            activate_contact_sensors=True,
            rigid_props=None if seqs[0].is_file() else rigid,
        )
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=spawn,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.08)),
    )


def verify_object_assignment(env) -> list[str]:
    """Each env must hold the object its assigned episode belongs to.

    Returns a list of problems, empty when the assignment is right. Mass is the
    fingerprint because every sequence's object is separately reconstructed, so
    the values differ (834 g, 843 g, 1140 g ...) even within one object class.
    """
    import torch

    command = env.command_manager.get_term("reference")
    masses = env.scene["object"].root_physx_view.get_masses().sum(dim=-1)
    # From the command term's OWN episode list. Reading `_sequences()` here
    # instead compared two values derived from the same source, so it agreed
    # with itself while the command term was using a different list entirely --
    # a check that cannot see the thing it exists to catch.
    if os.environ.get("SHARPA_MIXED_REFERENCE_FILE"):
        expected = [json.loads(Path(p).read_text())["mass_kg"] for p in command.cfg.sequences]
    else:
        expected = _masses_for([episode_key(e) for e in command.episodes])
    want = torch.tensor(expected, device=masses.device)[command.env_episode.cpu()]
    if getattr(env.cfg, "teacher_observation_dr", False):
        # Compare original asset masses for assignment, and separately check DR.
        original = env.scene["object"].data.default_mass.sum(dim=-1).cpu()
        ratio = masses.cpu() / original.clamp(min=1e-9)
        bad = ((original - want.cpu()).abs() > 1e-3) | (ratio < 0.8 - 1e-5) | (ratio > 1.2 + 1e-5)
    else:
        bad = (masses.cpu() - want.cpu()).abs() > 1e-3
    mass_dr = getattr(env.cfg, "dexcanvas_mass_dr_kg", None)
    if mass_dr is not None:
        kinds = torch.tensor(
            [json.loads(Path(p).read_text())["kind"] == "dexcanvas" for p in command.cfg.sequences],
            device="cpu",
        )
        selected = kinds[command.env_episode.cpu()]
        original = env.scene["object"].data.default_mass.sum(-1).cpu()
        low, high = mass_dr
        bad[selected] = (
            ((original[selected] - want.cpu()[selected]).abs() > 1e-3)
            | (masses.cpu()[selected] < low - 1e-5)
            | (masses.cpu()[selected] > high + 1e-5)
        )
    all_mass_dr = getattr(env.cfg, "object_mass_dr_kg", None)
    if all_mass_dr is not None:
        selected = command.object_present.cpu().bool()
        original = env.scene["object"].data.default_mass.sum(-1).cpu()
        low, high = all_mass_dr
        bad[selected] = (
            ((original[selected] - want.cpu()[selected]).abs() > 1e-3)
            | (masses.cpu()[selected] < low - 1e-5)
            | (masses.cpu()[selected] > high + 1e-5)
        )
    if not bool(bad.any()):
        return []
    idx = torch.nonzero(bad).flatten()[:6].tolist()
    return [
        f"env {i}: episode {int(command.env_episode[i])} wants "
        f"{float(want[i]) * 1000:.0f} g, sim has {float(masses[i]) * 1000:.0f} g"
        for i in idx
    ]


@configclass
class HandLocalSceneCfg(InteractiveSceneCfg):
    """Floating hand, one object, and the plate it starts on."""

    robot = sharpa_floating_cfg(SIDE, spider_colliders=SPIDER_COLLIDERS)

    object: RigidObjectCfg = _object_cfg()

    plate = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Plate",
        spawn=sim_utils.CuboidCfg(
            size=(0.4, 0.4, 0.02),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.55)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, _plate_top_z() - 0.01)),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=750.0),
    )


for _body in CONTACT_BODIES:
    setattr(
        HandLocalSceneCfg,
        f"grasp_{_body}",
        ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/{SIDE}_{_body}",
            history_length=3,
            # Single body per expression. A ContactSensorCfg whose prim_path
            # expands to MANY bodies silently reports an all-zero force_matrix
            # when filtered -- a 39-body probe read 0 N everywhere while a
            # single-body sensor on the same link read 26 N at the same step.
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
        ),
    )


for _finger in ("thumb", "index", "middle", "ring", "pinky"):
    setattr(
        HandLocalSceneCfg,
        f"tactile_{_finger}",
        ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/{SIDE}_{_finger}_elastomer",
            history_length=3,
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
        ),
    )


@configclass
class CommandsCfg:
    reference = SpiderReferenceCommandCfg(
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=False,
        data_root=DATA_ROOT,
        max_episodes=N_EPISODES,
        object_pos_noise=0.02 if DOMAIN_RANDOMIZATION else 0.0,
        object_yaw_noise=0.35 if DOMAIN_RANDOMIZATION else 0.0,
        # v0.5 P5: the wrist is imperfect, as an arm controller's is. Sampled per
        # env over 0-3 control steps (0-100 ms at 30 Hz) plus 5 mm of jitter.
        wrist_lag_max=3 if WRIST_RANDOMIZATION else 0,
        wrist_noise=0.005 if WRIST_RANDOMIZATION else 0.0,
        # EXPLICIT paths, not a second resolution. `_resolve_sequences` used to
        # re-derive its own list from `find_sequences`, which silently diverged
        # from the scene's asset list the moment `_replayable` started filtering
        # -- the objects were the 18 that replay, the references were the first
        # 18 by name, and the replay produced 169% and 236% of reference lift.
        sequences=[str(p) for p in _sequences()],
    )


@configclass
class ActionsCfg:
    """22 finger joint targets. The wrist is absent by construction."""

    hand = mdp.JointPositionActionCfg(
        asset_name="robot",
        # Explicit names in canonical order, with `preserve_order`. A regex here
        # resolves to the ARTICULATION's internal ordering, which is breadth-first
        # over the kinematic tree: `index_MCP_FE, middle_MCP_FE, pinky_CMC,
        # ring_MCP_FE, thumb_CMC_FE, ...`. The reference is in
        # `hand_joint_names` order, so component k of the action drove a
        # different joint than component k of the reference.
        #
        # Measured before the fix: `right_ring_PIP` sat at 0.000 rad with a
        # target of 1.365 while its applied torque was -0.133 N.m -- pushing
        # *away* from the target, because the value it received belonged to
        # another finger. Mean finger tracking error 0.38 rad, and the grasp
        # never closed.
        joint_names=HAND_ACTION_JOINTS,
        preserve_order=True,
        # `use_default_offset=True` would overwrite `offset` with the default
        # joint positions; the affine below is the normalisation, see
        # `_normalised_action_affine`.
        use_default_offset=False,
        scale=HAND_ACTION_SCALE,
        offset=HAND_ACTION_OFFSET,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Local controller inputs; object pose currently uses simulator truth.

        Hardware deployment requires perception and tactile mappings for these
        inputs; the floating wrist remains externally driven in this task.
        """

        hand_q = ObsTerm(func=mdp.hand_joint_pos, params={"command_name": "reference"})
        hand_dq = ObsTerm(func=mdp.hand_joint_vel, params={"command_name": "reference"})
        actions = ObsTerm(func=mdp.last_action)
        wrist_ctx = ObsTerm(func=mdp.wrist_context, params={"command_name": "reference"})
        object_pose = ObsTerm(func=mdp.object_pose_in_wrist, params={"command_name": "reference"})
        contact = ObsTerm(func=mdp.contact_forces, params={"sensor_names": TACTILE_SENSORS})

        # --- the sparse command (v0.5 P3). What a caller could actually say.
        phase = ObsTerm(func=mdp.phase_onehot, params={"command_name": "reference"})
        q_seed = ObsTerm(func=mdp.grasp_seed, params={"command_name": "reference"})
        goal_height = ObsTerm(func=mdp.target_height, params={"command_name": "reference"})

        # --- the dense reference, present only while SPARSE_COMMAND is False.
        hand_ref = ObsTerm(func=mdp.hand_reference, params={"command_name": "reference"})
        hand_ref_cmd = ObsTerm(
            func=mdp.hand_reference_command, params={"command_name": "reference"}
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            if SPARSE_COMMAND:
                # The actor loses the dense reference; the critic keeps it.
                self.hand_ref = None
                self.hand_ref_cmd = None

    @configclass
    class CriticCfg(PolicyCfg):
        """Privileged: keeps the dense reference the actor no longer sees.

        rsl-rl builds the value function from this group alone, so nothing here
        reaches the actor. Keeping the reference in the critic is what makes the
        comparison fair -- the value function can still tell a good state from a
        bad one, so a drop in performance under `SPARSE_COMMAND` is about the
        actor's information, not about the critic suddenly being blind.
        """

        def __post_init__(self):
            super().__post_init__()
            self.hand_ref = ObsTerm(func=mdp.hand_reference, params={"command_name": "reference"})
            self.hand_ref_cmd = ObsTerm(
                func=mdp.hand_reference_command, params={"command_name": "reference"}
            )
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    # Stage A is a tracking smoke test, so the reference term leads. Stage C
    # moves this weight onto task/contact when the dense reference leaves the
    # actor's observation (v0.5 §4.4).
    # Measured over 18 references, 3000 iterations each, per episode from frame 0:
    #
    #   weight    >=80%    mean lift    mean finger error
    #      6.0    17/18         98%           0.304 rad
    #     12.0    18/18         99%           0.143 rad   <- chosen
    #     24.0    15/18         82%           0.275 rad
    #
    # Single-peaked, and 24.0 is worse on BOTH axes -- including the tracking
    # it weights. Same mechanism as the `hand_ctrl` / `hand_q` split: the
    # reference pose is a CONTACT configuration, held in shape partly by the
    # object. Weight it far above `lift` and `contact` and the policy stops
    # grasping, and a hand that is not holding the object cannot be in that
    # configuration either. Its curve shows it: error bottoms at 0.237 around
    # iteration 1200 and climbs back to 0.274 by 2400 while lift keeps rising.
    #
    # Raised because at 6.0 `error_hand_q` ROSE during training (0.329 at
    # iteration 360 to 0.382 at 2700) while lift climbed -- the policy was
    # shedding tracking. The expectation was that this buys tracking back at
    # the cost of lift, since `object_lift` is capped at the reference height
    # and already saturated. That expectation was wrong in a useful way: BOTH
    # improved, at every matched iteration (600: 0.281 vs 0.336 rad; 900:
    # 22.3 vs 12.7 cm lift). Tracking and lifting are complementary here --
    # the reference hand poses ARE good grasps, so following them more closely
    # lifts sooner and higher. At 6.0 the term was simply too weak to matter,
    # which looked like a trade-off and was not one.
    hand_tracking = RewTerm(
        func=mdp.hand_pose_tracking, weight=12.0, params={"command_name": "reference", "std": 0.3}
    )
    object_tracking = RewTerm(
        func=mdp.object_position_tracking,
        weight=4.0,
        params={"command_name": "reference", "std": 0.08},
    )
    lift = RewTerm(func=mdp.object_lift, weight=6.0, params={"command_name": "reference"})
    # P5's second candidate fix, off by default so every number measured so far
    # stays reproducible. `object_tracking` above scores an ABSOLUTE object
    # position, which a lagging wrist cannot reach however well the hand holds
    # the object; this scores the object's offset from wherever the wrist
    # actually is, which it can. Weight 0 removes the term rather than merely
    # shrinking it, so the default configuration is the measured one.
    object_in_hand = RewTerm(
        func=mdp.object_pose_in_hand_tracking,
        weight=6.0 if OBJECT_IN_HAND_REWARD else 0.0,
        params={"command_name": "reference", "std": 0.08},
    )
    # Reads the links that carry the load, not only the pads. The pads stay as
    # TACTILE_SENSORS for the behaviour contract, which is deliberately about
    # fingertip contact; this term is about engaging the object at all.
    contact = RewTerm(
        func=mdp.contact_pattern,
        weight=1.0,
        params={"command_name": "reference", "sensor_names": GRASP_SENSORS, "force_threshold": 0.5},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    reference_done = DoneTerm(
        func=mdp.reference_exhausted, params={"command_name": "reference"}, time_out=True
    )
    dropped = DoneTerm(
        func=mdp.object_dropped, params={"command_name": "reference", "margin": 0.08}
    )


# SPIDER's `<pair ... friction="1 1 0.1 0 0">` on every finger-object contact.
# PhysX defaults to 0.5 static / 0.5 dynamic and combines by averaging, so
# without this the fingers grip at HALF the coefficient the reference was
# generated under. Measured consequence of the mismatch: in an open-loop replay
# the object shifts ~3 cm in the hand at the moment the fingers close (|error|
# 1.6 cm through the approach, 5.3 cm at closure, then flat at 3.2 cm to the
# end) -- acquired at the grasp transition, not accumulated as slip.
SPIDER_FINGER_FRICTION = 1.0

# Under P4 the friction is sampled around SPIDER's value rather than fixed at it.
# The nominal stays the centre, so a run with DOMAIN_RANDOMIZATION off is still
# the SPIDER-matched model and the two are comparable.
FRICTION_RANGE = (
    (0.6, 1.4) if DOMAIN_RANDOMIZATION else (SPIDER_FINGER_FRICTION, SPIDER_FINGER_FRICTION)
)


@configclass
class EventCfg:
    # `startup`, not `reset`: the material is a property of the spawned shapes.
    robot_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": FRICTION_RANGE,
            "dynamic_friction_range": FRICTION_RANGE,
            "restitution_range": (0.0, 0.0),
            "num_buckets": 16 if DOMAIN_RANDOMIZATION else 1,
        },
    )
    object_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "static_friction_range": FRICTION_RANGE,
            "dynamic_friction_range": FRICTION_RANGE,
            "restitution_range": (0.0, 0.0),
            "num_buckets": 16 if DOMAIN_RANDOMIZATION else 1,
        },
    )
    object_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "mass_distribution_params": (0.7, 1.3) if DOMAIN_RANDOMIZATION else (1.0, 1.0),
            "operation": "scale",
        },
    )
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")


@configclass
class HandLocalEnvCfg(ManagerBasedRLEnvCfg):
    # `replicate_physics=False` is REQUIRED as soon as the envs hold different
    # objects. With it True (the default) the cloner copies env_0's prims to
    # every env, so all 16 envs came up holding the first sequence's 834 g can
    # while their references belonged to 843 g, 1140 g, 507 g and 525 g objects.
    # Nothing errored -- the open-loop replay simply lifted 11.42 cm instead of
    # 30.47 and the finger error looked plausible at 0.063 rad.
    scene: HandLocalSceneCfg = HandLocalSceneCfg(
        num_envs=256, env_spacing=1.0, replicate_physics=False
    )
    commands: CommandsCfg = CommandsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self) -> None:
        self.decimation = 4
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation
        # SPIDER's dexycb rollouts are 1.75 s; leave headroom for a hold.
        self.episode_length_s = 3.0

        self.sim.physx.solver_type = 1
        self.sim.physx.max_position_iteration_count = 8
        self.sim.physx.max_velocity_iteration_count = 0
        self.sim.physx.bounce_threshold_velocity = 0.2
        self.sim.physx.gpu_max_rigid_contact_count = 2**23
        self.sim.physx.gpu_max_rigid_patch_count = 5 * 2**18
