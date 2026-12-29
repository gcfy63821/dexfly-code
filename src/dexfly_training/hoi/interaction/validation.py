"""Command syntax and scene/time validation; acceptance is not physical feasibility."""

import copy
import json
import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator

FINGERS = ("thumb", "index", "middle", "ring", "little")
SCHEMA = json.loads((Path(__file__).parent / "schemas/action_spec.schema.json").read_text())
VALIDATOR = Draft202012Validator(SCHEMA)


class Requirement(StrEnum):
    REQUIRED = "REQUIRED"
    PREFERRED = "PREFERRED"
    FORBIDDEN = "FORBIDDEN"
    UNSPECIFIED = "UNSPECIFIED"


class SpecError(ValueError):
    def __init__(self, code, reason):
        self.code = code
        self.reason = reason
        super().__init__(f"{code}: {reason}")


@dataclass
class ActionSpec:
    """Validated JSON with explicit, four-state contact semantics."""

    data: dict

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict):
            raise SpecError("SPEC_INVALID", "ActionSpec must be an object")
        errors = sorted(VALIDATOR.iter_errors(data), key=lambda e: str(list(e.path)))
        if errors:
            raise SpecError("SPEC_INVALID", f"{list(errors[0].path)}: {errors[0].message}")
        value = copy.deepcopy(data)
        if not math.isfinite(value["wrist_source"]["time_origin_s"]):
            raise SpecError("SPEC_INVALID", "time origin must be finite")
        # Missing data never becomes forbidden, required or preferred.
        contacts = value["hand"]["contacts"]
        value["hand"]["contacts"] = {f: contacts.get(f, "UNSPECIFIED") for f in FINGERS}
        return cls(value)

    @property
    def requirements(self):
        return {f: Requirement(v) for f, v in self.data["hand"]["contacts"].items()}

    def to_dict(self):
        return copy.deepcopy(self.data)


@dataclass
class RecordedWristTrajectory:
    trajectory_id: str
    source_clip_id: str
    alignment_id: str
    parent_frame: str
    child_frame: str
    timestamps_s: np.ndarray
    poses: np.ndarray  # already aligned SE(3), parent-from-child, (N,4,4)
    source_kind: str  # ORIGINAL_ROBOT / ORIGINAL_HUMAN; other sources diagnostic only

    def validate(self, allow_diagnostic=False):
        times = np.asarray(self.timestamps_s)
        poses = np.asarray(self.poses)
        if (
            any(
                not isinstance(s, str) or not s
                for s in (
                    self.trajectory_id,
                    self.source_clip_id,
                    self.alignment_id,
                    self.parent_frame,
                    self.child_frame,
                )
            )
            or self.parent_frame == self.child_frame
        ):
            raise SpecError(
                "FRAME_INVALID", "trajectory IDs and distinct parent/child frames required"
            )
        allowed = ("ORIGINAL_ROBOT", "ORIGINAL_HUMAN") + (
            ("SYNTHETIC_DIAGNOSTIC",) if allow_diagnostic else ()
        )
        if self.source_kind not in allowed:
            raise SpecError(
                "UNSUPPORTED",
                "V0 requires traceable original recorded wrist; derived replay is diagnostic only",
            )
        if (
            times.ndim != 1
            or len(times) < 2
            or not np.isfinite(times).all()
            or not (np.diff(times) > 0).all()
        ):
            raise SpecError(
                "TIME_INVALID", "wrist timestamps must be finite and strictly increasing"
            )
        if poses.shape != (len(times), 4, 4) or not np.isfinite(poses).all():
            raise SpecError("FRAME_INVALID", "finite synchronized SE(3) wrist poses required")
        r = poses[:, :3, :3]
        if (
            not np.allclose(poses[:, 3, :], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(r), 1, atol=1e-5)
        ):
            raise SpecError("FRAME_INVALID", "wrist poses must be rigid SE(3) transforms")


@dataclass
class SceneSnapshot:
    snapshot_id: str
    observed_at_s: float
    expires_at_s: float
    object_id: str
    object_frame: str
    alignment_id: str
    parts: set[str]
    contact_region_parts: set[str]
    wrist: RecordedWristTrajectory


def validate_action_spec(data, scene, now_s, previous=None):
    """Validate before an update is accepted, without modifying scene or wrist.

    No IK/collision witness is implied. Compilation and physical validation are
    separate stages. Missing contact annotations do not alter task requirements.
    """
    spec = ActionSpec.parse(data)
    v = spec.data
    if (
        not all(math.isfinite(t) for t in (now_s, scene.observed_at_s, scene.expires_at_s))
        or scene.expires_at_s <= scene.observed_at_s
    ):
        raise SpecError("TIME_INVALID", "invalid observation clock")
    if (
        now_s < scene.observed_at_s
        or now_s >= scene.expires_at_s
        or v["perception_snapshot_id"] != scene.snapshot_id
    ):
        raise SpecError("STALE_SCENE", "snapshot mismatches or is outside validity interval")
    scene.wrist.validate()
    if not scene.object_frame or scene.object_frame == scene.wrist.child_frame:
        raise SpecError("FRAME_INVALID", "distinct object frame must be known")
    if v["target"]["object_id"] != scene.object_id or v["target"]["part_id"] not in scene.parts:
        raise SpecError("TARGET_UNKNOWN", "object or part is absent from scene")
    if v["target"]["part_id"] not in scene.contact_region_parts:
        raise SpecError("REGION_MISSING", "part has no validated contact region")
    source = v["wrist_source"]
    w = scene.wrist
    if (
        source["wrist_trajectory_ref"] != w.trajectory_id
        or source["source_clip_id"] != w.source_clip_id
    ):
        raise SpecError(
            "WRIST_REFERENCE_UNKNOWN", "wrist reference must match recorded source clip"
        )
    if source["alignment_id"] != w.alignment_id or scene.alignment_id != w.alignment_id:
        raise SpecError("ALIGNMENT_MISMATCH", "wrist, object and command must share alignment")
    if not w.timestamps_s[0] <= source["time_origin_s"] < w.timestamps_s[-1]:
        raise SpecError("TIME_INVALID", "time origin lies outside recorded clip")
    if previous is not None:
        # Revision bookkeeping belongs to the coordinator. A contact-only
        # update cannot silently replace the scene alignment or wrist source.
        if v["action_id"] == previous.data["action_id"] and source != previous.data["wrist_source"]:
            raise SpecError(
                "CONFLICT", "same action update changes recorded wrist source or timeline"
            )
    return spec
