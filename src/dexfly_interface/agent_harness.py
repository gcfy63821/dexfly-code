"""Agent-facing pose lookup and frozen joint-prompt policy calls.

The host owns feedback construction, the control clock, and actuator writes.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .inference import StudentRuntime
from .button_grasp import ButtonGraspInterface


@dataclass(frozen=True)
class PoseCandidate:
    grasp_id: int
    name: str
    prompt: dict
    pregrasp_q_rad: tuple[float, ...]
    source_key: str | None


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

    def __init__(self, checkpoint, *, pose_bank=None, device="cpu", hand_side="right"):
        self.policy = JointPromptPolicy(checkpoint, device=device, hand_side=hand_side)
        self.grasps = PoseBank(pose_bank, joint_names=self.policy.joint_names)
        self.poses = (HandPoseBank(joint_names=self.policy.joint_names)
                      if hand_side == "right" else None)
        self.checkpoint = str(checkpoint)
        self.device = device
        self.hand_side = hand_side
        self.controller = None
        self.selected = None
        self.button = False

    def describe(self):
        return {"hand_side": self.hand_side, "control_hz": 30,
                "joint_names": list(self.policy.joint_names),
                "required_feedback": "calibrated local_frame [107] at 30 Hz",
                "output": "22 finger joint position targets in radians",
                "wrist_control": "external host"}

    def list_hand_poses(self, name=None):
        return [] if self.poses is None else self.poses.search(name=name)

    def list_grasps(self, *, grasp_id=None, name=None):
        return self.grasps.search(grasp_id=grasp_id, name=name)

    def select_grasp(self, grasp_id):
        candidate = self.grasps.preview(grasp_id)
        self.controller = ButtonGraspInterface(
            self.checkpoint, candidate.pregrasp_q_rad, candidate.prompt["q"],
            device=self.device)
        self.controller.reset()
        self.selected = candidate
        self.button = False
        return candidate

    def activate(self):
        if self.controller is None:
            raise RuntimeError("Select a grasp before activation")
        self.button = True

    def release(self):
        self.button = False

    def reset(self):
        if self.controller is not None:
            self.controller.reset()
        self.button = False
        self.selected = None
        self.controller = None

    def tick(self, local_frame):
        if self.controller is None:
            raise RuntimeError("Select a grasp before calling tick")
        return self.controller.step(local_frame, self.button)
