"""Load SPIDER `retarget_full` Sharpa sequences into a hand-only episode.

`HAND_S0_TODO` P0 / v0.5 §2.1, §3.1. Reads one retargeted sequence and returns
the pieces System 0 needs, with the wrist kept as **context** rather than as an
action -- which is what the data already is: SPIDER's 28-D `ctrl` is 6 wrist
actuators plus the same 22 Sharpa finger joints this repo drives, in the same
order (`scripts/data/audit_spider_sharpa.py`, 40/40 on dexycb).

qpos layout, measured rather than assumed
-----------------------------------------
MuJoCo orders `qpos` by joint declaration. Read off `scene.xml` and verified
numerically (object quaternion norm is exactly 1 over every frame):

    qpos[ 0: 3]  right_pos_{x,y,z}     slide   wrist translation
    qpos[ 3: 6]  right_rot_{x,y,z}     hinge   wrist rotation
    qpos[ 6:28]  22 finger joints      hinge   the System 0 action's state
    qpos[28:35]  right_object_joint    free    object pose (3 pos + 4 quat)

Two traps this module exists to avoid
-------------------------------------
**The leading axis is not an optimizer iteration.** `trajectory_mjwp.npz` stores
`qpos` as `(7, 25, 35)`, and it is tempting to read 7 as "iterations" and take
the last. It is not: flattening gives 175 steps, which equals `metrics.sim_steps`
exactly, and the flattened `time` is strictly monotonic with a uniform 0.01 s
step. Taking one slice would train on 1/7 of every trajectory.

**`frequency` in `trajectory_kinematic.npz` is wrong.** It reads 50.0 on all 40
audited sequences, which would make a 21-frame reference 0.42 s long while its
own rollout runs 1.75 s. `config.yaml`'s `ref_dt` (0.08) is the real value.
Resampling on `frequency` would run every reference 4x too fast, so this module
derives the reference rate from the rollout duration and refuses the field.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .handedness import resolve_hand_side

__all__ = ["SpiderEpisode", "QPOS_LAYOUT", "load_spider_sequence", "find_sequences"]

# (start, stop) into the 35-D qpos.
QPOS_LAYOUT = {
    "wrist_pos": (0, 3),
    "wrist_rot": (3, 6),
    "hand": (6, 28),
    "object_pos": (28, 31),
    "object_quat": (31, 35),
}
N_WRIST_CTRL = 6
N_HAND = 22


@dataclass
class SpiderEpisode:
    """One retargeted Sharpa interaction, split the way v0.5 needs it."""

    sequence: str
    source: str
    hand_q: np.ndarray  # (T, 22) finger joint angles
    hand_ctrl: np.ndarray  # (T, 22) RAW finger targets, as stored
    hand_ctrl_applied: np.ndarray  # (T, 22) after ctrlrange clamping -- the real action
    ctrl_range: np.ndarray  # (2, 22) the clamp used
    wrist_pos: np.ndarray  # (T, 3)
    wrist_rot: np.ndarray  # (T, 3) the 3 hinge angles, NOT a quaternion
    wrist_ctrl: np.ndarray  # (T, 6) wrist targets -- context, never an action
    object_pos: np.ndarray  # (T, 3)
    object_quat: np.ndarray  # (T, 4) MuJoCo order (w, x, y, z)
    time: np.ndarray  # (T,) seconds, uniform
    sim_dt: float
    reference: dict  # the kinematic reference, same layout
    ref_dt: float
    metrics: dict
    joint_names: tuple[str, ...]
    lineage: dict = field(default_factory=dict)
    hand_side: str | None = None

    @property
    def clipped_fraction(self) -> float:
        """Share of raw `ctrl` components that MuJoCo clamps before applying.

        Measured 19.2% on dexycb sequences, mean 0.054 rad clipped. That is not
        noise: BC on the raw values spends a fifth of its gradient matching
        numbers the simulator throws away. `hand_ctrl_applied` is what was
        actually commanded and is what an action target should be.

        The same trap was measured on this repo's own teacher, where 46.5% of
        action components fell outside [-1,1] and `DaggerPPO.clip_teacher_actions`
        was added for it.
        """
        return float(np.mean(self.hand_ctrl != self.hand_ctrl_applied))

    @property
    def n_steps(self) -> int:
        return int(self.hand_q.shape[0])

    @property
    def duration_s(self) -> float:
        return float(self.time[-1] - self.time[0]) if self.n_steps > 1 else 0.0


def _split_qpos(qpos: np.ndarray) -> dict[str, np.ndarray]:
    if qpos.shape[-1] != 35:
        raise ValueError(
            f"expected 35-D qpos, got {qpos.shape[-1]}; the model is not the "
            "audited Sharpa scene and the layout below does not apply"
        )
    return {name: qpos[..., a:b] for name, (a, b) in QPOS_LAYOUT.items()}


def _flatten_rollout(array: np.ndarray) -> np.ndarray:
    """(chunks, steps, D) -> (chunks*steps, D). See the module docstring."""
    array = np.asarray(array)
    return array.reshape(-1, array.shape[-1]) if array.ndim == 3 else array


def _finger_ctrl_range(scene_xml: Path, side: str) -> np.ndarray:
    """(2, 22) ctrlrange for the finger actuators, in `joint_names` order."""
    import xml.etree.ElementTree as ET

    from ..robots.constants import hand_joint_names

    actuators = {a.get("joint"): a for a in ET.parse(scene_xml).getroot().find("actuator")}
    lo, hi = [], []
    for joint in hand_joint_names(side):
        a = actuators.get(joint)
        if a is None or not a.get("ctrlrange"):
            raise KeyError(
                f"{scene_xml}: no ctrlrange for {joint}; the applied action cannot be reconstructed"
            )
        values = [float(x) for x in a.get("ctrlrange").split()]
        lo.append(values[0])
        hi.append(values[1])
    return np.array([lo, hi], dtype=np.float32)


def find_sequences(root: str | Path, source: str | None = None, side: str = "right") -> list[Path]:
    root = Path(root)
    pattern = f"processed/{source or '*'}/sharpa/{side}/*/scene.xml"
    return sorted(p.parent for p in root.glob(pattern))


def _source_from_path(sequence_dir: Path, config: dict) -> str:
    """`processed/<source>/sharpa/<side>/<sequence>` -> `<source>`."""
    parts = sequence_dir.resolve().parts
    if "processed" in parts:
        i = parts.index("processed")
        if len(parts) > i + 1:
            return parts[i + 1]
    return str(config.get("dataset_name", "unknown"))


def load_spider_sequence(
    sequence_dir: str | Path, data_id: int = 0, side: str | None = None
) -> SpiderEpisode:
    """Load one sequence. Raises rather than guessing when the layout disagrees."""
    sequence_dir = Path(sequence_dir)
    import xml.etree.ElementTree as ET

    from ..robots.constants import hand_joint_names

    canonical = set(hand_joint_names("left") + hand_joint_names("right"))
    declared = [
        a.get("joint")
        for a in ET.parse(sequence_dir / "scene.xml").getroot().find("actuator")
        if a.get("joint") in canonical
    ]
    side = resolve_hand_side({"hand_side": side}, declared)
    run = sequence_dir / str(data_id)
    mjwp_path = run / "trajectory_mjwp.npz"
    kin_path = run / "trajectory_kinematic.npz"
    for path in (mjwp_path, kin_path, run / "config.yaml", run / "metrics.json"):
        if not path.is_file():
            raise FileNotFoundError(path)

    config = yaml.safe_load((run / "config.yaml").read_text())
    metrics = json.loads((run / "metrics.json").read_text())

    with np.load(mjwp_path, allow_pickle=True) as d:
        qpos = _flatten_rollout(d["qpos"])
        ctrl = _flatten_rollout(d["ctrl"])
        time = np.asarray(d["time"]).reshape(-1)

    steps = np.diff(time)
    if steps.size and not np.all(steps > 0):
        raise ValueError(
            f"{sequence_dir.name}: flattened `time` is not monotonic, so the leading axis "
            "is not a chunk index; the rollout cannot be flattened"
        )
    expected = metrics.get("sim_steps")
    if expected is not None and len(qpos) != expected:
        raise ValueError(
            f"{sequence_dir.name}: flattened rollout is {len(qpos)} steps but "
            f"metrics.sim_steps is {expected}; the chunk layout is not what it seems"
        )
    if ctrl.shape[-1] != N_WRIST_CTRL + N_HAND:
        raise ValueError(
            f"{sequence_dir.name}: ctrl is {ctrl.shape[-1]}-D, expected {N_WRIST_CTRL + N_HAND}"
        )

    parts = _split_qpos(qpos)
    sim_dt = float(np.median(steps)) if steps.size else float(config.get("sim_dt", 0.01))

    with np.load(kin_path, allow_pickle=True) as d:
        ref_qpos = np.asarray(d["qpos"])
        reference = _split_qpos(ref_qpos)
        for extra in ("contact", "contact_pos"):
            if extra in d.files:
                reference[extra] = np.asarray(d[extra])

    # The reference rate comes from the rollout it belongs to, never from the
    # file's own `frequency` field -- see the module docstring.
    duration = float(time[-1] - time[0]) + sim_dt if len(time) > 1 else 0.0
    ref_dt = float(config.get("ref_dt") or (duration / max(len(ref_qpos), 1)))

    from ..robots.constants import hand_joint_names

    # `ctrl` is stored RAW. `ctrlrange` is declared on every actuator and the
    # model compiles with autolimits, so MuJoCo clamps before applying -- 19.2%
    # of finger components on the audited sequences sit outside it. Store both,
    # and let the clamp be inspectable rather than implicit.
    ctrl_range = _finger_ctrl_range(sequence_dir / "scene.xml", side)
    hand_ctrl_raw = ctrl[:, N_WRIST_CTRL:].astype(np.float32)
    hand_ctrl_applied = np.clip(hand_ctrl_raw, ctrl_range[0], ctrl_range[1])

    return SpiderEpisode(
        sequence=sequence_dir.name,
        # From the PATH, not `config["dataset_name"]`. The config field is
        # optional and a source written by this repo may omit it, in which case
        # it silently became "unknown" -- and `episode_key()` builds uniqueness
        # on this value, so 21 references collapsed into one bogus "unknown"
        # source and their lookups failed. The path is where the sequence was
        # actually loaded from, so it cannot disagree with reality.
        source=_source_from_path(sequence_dir, config),
        hand_q=parts["hand"].astype(np.float32),
        hand_ctrl=hand_ctrl_raw,
        hand_ctrl_applied=hand_ctrl_applied.astype(np.float32),
        ctrl_range=ctrl_range,
        wrist_pos=parts["wrist_pos"].astype(np.float32),
        wrist_rot=parts["wrist_rot"].astype(np.float32),
        wrist_ctrl=ctrl[:, :N_WRIST_CTRL].astype(np.float32),
        object_pos=parts["object_pos"].astype(np.float32),
        object_quat=parts["object_quat"].astype(np.float32),
        time=time.astype(np.float64),
        sim_dt=sim_dt,
        reference={k: np.asarray(v, dtype=np.float32) for k, v in reference.items()},
        ref_dt=ref_dt,
        metrics=metrics,
        joint_names=tuple(hand_joint_names(side)),
        hand_side=side,
        lineage={
            "source_type": "human_derived_simulated",
            "source_reference_family": f"{config.get('dataset_name')}/{sequence_dir.name}",
            "root_reference_id": str(config.get("task", sequence_dir.name)),
            "proposal_generator": "SPIDER retarget_full",
            "proposal_seed": config.get("seed"),
            "object_asset_id": str(config.get("task", "")),
            "simulator_version": f"spider/{config.get('simulator', '?')}",
            # Deliberately absent: only a contract evaluator on an executed
            # rollout may set `strategy_measured`.
            "strategy_requested": None,
        },
    )
