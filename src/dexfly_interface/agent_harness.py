"""Agent-facing pose lookup and frozen joint-prompt policy calls.

The host owns feedback construction, the control clock, and actuator writes.
"""
from collections import deque
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np

from .deployment import GraspDeployment
from .inference import StudentRuntime
from .button_grasp import ButtonGraspInterface


@dataclass(frozen=True)
class PoseCandidate:
    grasp_id: int
    name: str
    prompt: dict
    pregrasp_q_rad: tuple[float, ...]
    source_key: str | None
    pregrasp_closure_percent: float = 0.0


@dataclass(frozen=True)
class HandPose:
    name: str
    q_rad: tuple[float, ...]
    width_m: float | None


class HandPoseBank:
    """The small named open/tripod/power hand-pose collection."""

    def __init__(self, path=None, *, joint_names):
        path = Path(path) if path is not None else Path(__file__).with_name("pregrasps.json")
        data = json.loads(path.read_text())
        if data.get("joint_names") != list(joint_names):
            raise ValueError("Hand pose bank joint order differs from policy")
        self.entries = {}
        for row in data["poses"]:
            q = np.asarray(row["q"], dtype=float)
            if q.shape != (22,) or not np.isfinite(q).all():
                raise ValueError(f"Invalid hand pose {row['name']}")
            if row["name"] in self.entries:
                raise ValueError(f"Duplicate hand pose {row['name']}")
            self.entries[row["name"]] = HandPose(
                row["name"], tuple(float(v) for v in q), row.get("width_m")
            )

    def search(self, *, name=None):
        return [pose for pose in self.entries.values()
                if name is None or name.lower() in pose.name.lower()]

    def preview(self, name):
        return self.entries[name]


class PoseBank:
    """Read the bundled 31 reference-derived Dexonomy hand goals."""

    def __init__(self, path=None, *, joint_names):
        if path is None:
            side = "left" if all(name.startswith("left_") for name in joint_names) else "right"
            filename = ("dexonomy31_left_q_context.json" if side == "left"
                        else "dexonomy31_q_context.json")
            path = Path(__file__).with_name("data") / filename
        data = json.loads(Path(path).read_text())
        names = data.get("joint_names")
        if data.get("units") != "radians" or names != list(joint_names):
            raise ValueError("Pose bank units or joint order differ from policy")
        self.joint_names = tuple(names)
        self.entries = {}
        for row in data["goals"]:
            key = int(row["grasp_id"].split("_", 1)[0])
            if key in self.entries:
                raise ValueError(f"Duplicate grasp ID {key}")
            for field in ("desired_q", "pregrasp_q"):
                q = np.asarray(row[field], dtype=float)
                if q.shape != (22,) or not np.isfinite(q).all():
                    raise ValueError(f"Invalid {field} for grasp {key}")
            self.entries[key] = PoseCandidate(
                key, row["grasp_id"], {"q": tuple(float(v) for v in row["desired_q"])},
                tuple(float(v) for v in row["pregrasp_q"]), row.get("source_key")
            )

    def search(self, *, grasp_id=None, name=None, limit=31, interface="joint_pose"):
        if interface != "joint_pose":
            raise ValueError("This pose bank contains joint-pose goals")
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be positive")
        rows = (self.entries.values() if grasp_id is None else [self.entries[int(grasp_id)]])
        return [row for row in rows if name is None or name.lower() in row.name.lower()][:limit]

    def preview(self, grasp_id, *, interface="joint_pose"):
        return self.search(grasp_id=grasp_id, interface=interface, limit=1)[0]


class JointPromptPolicy:
    """Stateless H8x107 inference for a host-owned control loop."""

    def __init__(self, checkpoint, *, device="cpu", hand_side="right"):
        self.runtime = StudentRuntime(checkpoint, device=device)
        if self.runtime.frame_width != 129:
            raise ValueError("Expected a joint-prompt checkpoint")
        metadata = self.runtime.metadata
        side = metadata.get("hand_side", "right")
        if side != hand_side:
            raise ValueError("Checkpoint hand side differs from requested hand")
        names = tuple(metadata["joint_names"])
        if side == "left" and all(name.startswith("right_") for name in names):
            names = tuple("left_" + name.removeprefix("right_") for name in names)
        if len(names) != 22 or len(set(names)) != 22 or not all(name.startswith(side + "_") for name in names):
            raise ValueError("Checkpoint joint order is invalid for this hand")
        self.joint_names = names
        self.offset = self.runtime.offset.cpu().numpy().copy()
        self.scale = self.runtime.scale.cpu().numpy().copy()
        self.metadata = metadata

    def infer(self, history, goal):
        if goal.q_rad is None:
            raise ValueError("Joint prompt is required")
        return self.runtime.infer_history(history, goal_q=goal.q_rad)


class DexFlyGraspTool:
    """Agent selects intent; the host calls ``tick`` at the policy frequency.

    The tool returns desired hand joint positions only. It never reads a device,
    moves the wrist, or writes to an actuator.
    """

    def __init__(self, checkpoint, *, pose_bank=None, device="cpu", hand_side="right",
                 real_hand=False):
        if real_hand and hand_side != "right":
            raise ValueError("Measured deployment supports the right hand only")
        self.real_hand = real_hand
        self.pregrasp_history = deque(maxlen=8)
        self.policy = (GraspDeployment(checkpoint, device=device) if real_hand else
                       JointPromptPolicy(checkpoint, device=device, hand_side=hand_side))
        self.grasps = PoseBank(pose_bank, joint_names=self.policy.joint_names)
        self.poses = (HandPoseBank(joint_names=self.policy.joint_names)
                      if hand_side == "right" else None)
        self.checkpoint = str(checkpoint)
        self.device = device
        self.hand_side = hand_side
        self.controller = None
        self.selected = None
        self.base_pregrasp_q = None
        self.pregrasp_closure_percent = 0.0
        self.button = False

    def describe(self):
        return {"hand_side": self.hand_side, "control_hz": 30,
                "joint_names": list(self.policy.joint_names),
                "required_feedback": ("HandSample at 30 Hz with eight measured pregrasp frames"
                                      if self.real_hand else "calibrated local_frame [107] at 30 Hz"),
                "output": "22 finger joint position targets in radians",
                "wrist_control": "external host"}

    def list_hand_poses(self, name=None):
        return [] if self.poses is None else self.poses.search(name=name)

    def list_grasps(self, *, grasp_id=None, name=None):
        return self.grasps.search(grasp_id=grasp_id, name=name)

    def select_grasp(self, grasp_id, pregrasp_closure_percent=0.0):
        closure = self._closure_value(pregrasp_closure_percent)
        candidate = self.grasps.preview(grasp_id)
        self.controller = self.policy if self.real_hand else ButtonGraspInterface(
            self.checkpoint, candidate.pregrasp_q_rad, candidate.prompt["q"],
            device=self.device)
        self.controller.reset()
        self.selected = candidate
        self.base_pregrasp_q = np.asarray(candidate.pregrasp_q_rad, dtype=np.float32)
        self.button = False
        return self.set_pregrasp_closure(closure)

    @staticmethod
    def _closure_value(percent):
        if isinstance(percent, bool):
            raise ValueError("Pregrasp closure percent must be a number from 0 to 100")
        try:
            value = float(percent)
        except (TypeError, ValueError) as exc:
            raise ValueError("Pregrasp closure percent must be a number from 0 to 100") from exc
        if not np.isfinite(value) or not 0 <= value <= 100:
            raise ValueError("Pregrasp closure percent must be from 0 to 100")
        return value

    def set_pregrasp_closure(self, percent):
        """Interpolate pregrasp from its reference pose (0%) to goal (100%)."""
        if self.controller is None:
            raise RuntimeError("Select a grasp before adjusting pregrasp")
        value = self._closure_value(percent)
        fraction = np.float32(value / 100)
        goal = np.asarray(self.selected.prompt["q"], dtype=np.float32)
        adjusted = self.base_pregrasp_q + fraction * (goal - self.base_pregrasp_q)
        if self.real_hand:
            if self.button:
                raise RuntimeError("Release before adjusting the measured pregrasp")
            self.pregrasp_history.clear()
        else:
            self.controller.pregrasp_q = adjusted.copy()
        self.pregrasp_closure_percent = value
        self.selected = replace(self.selected, pregrasp_q_rad=tuple(float(x) for x in adjusted),
                                pregrasp_closure_percent=value)
        return self.selected

    def adjust_pregrasp_closure(self, delta_percent):
        """Button-like relative adjustment, saturating at 0% and 100%."""
        if isinstance(delta_percent, bool):
            raise ValueError("delta_percent must be a finite number")
        try:
            delta = float(delta_percent)
        except (TypeError, ValueError) as exc:
            raise ValueError("delta_percent must be a finite number") from exc
        if not np.isfinite(delta):
            raise ValueError("delta_percent must be a finite number")
        return self.set_pregrasp_closure(np.clip(self.pregrasp_closure_percent + delta, 0, 100))

    def activate(self):
        if self.controller is None:
            raise RuntimeError("Select a grasp before activation")
        if self.real_hand and len(self.pregrasp_history) != 8:
            raise RuntimeError("Collect eight measured pregrasp frames before activation")
        self.button = True

    def release(self):
        self.button = False
        self.pregrasp_history.clear()
        if self.controller is not None:
            self.controller.reset()

    def reset(self):
        self.release()
        self.selected = None
        self.base_pregrasp_q = None
        self.pregrasp_closure_percent = 0.0
        self.controller = None

    def observe_pregrasp(self, sample, observed_s):
        """Host only. Buffer fresh samples after reaching the selected pose."""
        if not self.real_hand or self.selected is None or self.button:
            raise RuntimeError("Select a measured pregrasp with the button released")
        self.pregrasp_history.append((sample, observed_s))

    def tick(self, local_frame, *, now_s=None):
        if self.controller is None:
            raise RuntimeError("Select a grasp before calling tick")
        if not self.real_hand:
            return self.controller.step(local_frame, self.button)
        if not self.button:
            return None
        try:
            if self.controller.mode == "idle":
                self.controller.start(goal_q=self.selected.prompt["q"],
                                      pregrasp_q=self.selected.pregrasp_q_rad,
                                      history=self.pregrasp_history, now_s=now_s)
            return self.controller.step(local_frame, now_s=now_s)
        except Exception:
            self.release()
            raise
