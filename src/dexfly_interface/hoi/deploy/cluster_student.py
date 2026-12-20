"""C0-C5 command student deployment; no Isaac Lab or object-state dependency."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dexfly_interface.hoi.assets import GENERATED_DIR
from dexfly_interface.hoi.interaction.c0_command_student import (
    PHASES,
    C0CommandRuntime,
)
from dexfly_interface.hoi.robots.constants import FINGER_NAMES, HAND_JOINT_SUFFIXES

# The real-hand normal-mode ranges measured by dexx_release's
# sim2real/real_hand_limits.py, in the SDK/cfg joint order.
REAL_LIMITS = np.asarray(
    [
        [-0.087, 1.833],
        [-0.307, 0.061],
        [-0.436, 1.309],
        [-0.307, 0.308],
        [0, 1.658],
        [-0.175, 1.466],
        [-0.309, 0.106],
        [0, 1.658],
        [0, 1.309],
        [-0.175, 1.466],
        [-0.136, 0.159],
        [0, 1.658],
        [0, 1.309],
        [-0.175, 1.466],
        [-0.027, 0.147],
        [0, 1.658],
        [0, 1.309],
        [0.008, 0.250],
        [-0.175, 1.466],
        [-0.026, 0.306],
        [0, 1.658],
        [0, 1.309],
    ],
    dtype=np.float32,
)


def palm_twist_from_world(palm_quat_wxyz, linear_world_m_s, angular_world_rad_s) -> np.ndarray:
    """Rotate measured wrist velocities into the palm frame used by training."""
    q = np.asarray(palm_quat_wxyz, np.float32)
    v = np.asarray(linear_world_m_s, np.float32)
    w = np.asarray(angular_world_rad_s, np.float32)
    if (
        q.shape != (4,)
        or v.shape != (3,)
        or w.shape != (3,)
        or not all(np.isfinite(a).all() for a in (q, v, w))
    ):
        raise ValueError("Expected finite palm quaternion wxyz and two world-frame 3D velocities")
    norm = np.linalg.norm(q)
    if abs(norm - 1) > 1e-3:
        raise ValueError("Palm quaternion must be normalized")
    qw, qx, qy, qz = q / norm
    rot = np.asarray(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        np.float32,
    )
    return np.concatenate((rot.T @ v, rot.T @ w))


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(
        [
            [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
        ],
        dtype=np.float32,
    )


class TipFrameFK:
    """Elastomer-local to palm rotation from the same hand URDF as training."""

    def __init__(self, urdf: str | Path | None = None):
        if urdf is None:
            urdf = GENERATED_DIR / "right_sharpa_floating.urdf"
        root = ET.parse(urdf).getroot()
        children = {}
        for joint in root.findall("joint"):
            parent = joint.find("parent").attrib["link"]
            child = joint.find("child").attrib["link"]
            origin = joint.find("origin")
            rpy = (
                np.fromstring(origin.get("rpy", "0 0 0"), sep=" ", dtype=np.float32)
                if origin is not None
                else np.zeros(3)
            )
            # URDF fixed-origin rotation is Rz(yaw) Ry(pitch) Rx(roll).
            fixed = (
                _rotation(np.array([0, 0, 1]), rpy[2])
                @ _rotation(np.array([0, 1, 0]), rpy[1])
                @ _rotation(np.array([1, 0, 0]), rpy[0])
            )
            axis_tag = joint.find("axis")
            axis = (
                np.fromstring(axis_tag.get("xyz", "1 0 0"), sep=" ", dtype=np.float32)
                if axis_tag is not None
                else np.array([1, 0, 0], np.float32)
            )
            children[child] = (parent, joint.attrib["name"], joint.attrib["type"], fixed, axis)
        self.chains = []
        for finger in FINGER_NAMES:
            link = f"right_{finger}_elastomer"
            chain = []
            while link != "right_hand_C_MC":
                if link not in children:
                    raise ValueError(f"{link} is not attached to right_hand_C_MC in {urdf}")
                step = children[link]
                chain.append(step)
                link = step[0]
            self.chains.append(chain[::-1])

    def rotations(self, q_rad) -> np.ndarray:
        q = np.asarray(q_rad, dtype=np.float32)
        if q.shape != (22,) or not np.isfinite(q).all():
            raise ValueError("Expected finite 22-joint Sharpa state")
        q_by_name = dict(zip((f"right_{n}" for n in HAND_JOINT_SUFFIXES), q, strict=False))
        result = []
        for chain in self.chains:
            rot = np.eye(3, dtype=np.float32)
            for _, name, kind, fixed, axis in chain:
                rot = rot @ fixed
                if kind in ("revolute", "continuous"):
                    rot = rot @ _rotation(axis, float(q_by_name[name]))
                elif kind != "fixed":
                    raise ValueError(f"Unsupported hand joint {name}: {kind}")
            result.append(rot)
        return np.stack(result)


@dataclass(frozen=True)
class HandCommand:
    grasp_id: int
    phase: str

    def __post_init__(self):
        if not isinstance(self.grasp_id, int) or self.grasp_id < 0:
            raise ValueError("grasp_id must be a nonnegative integer")
        if self.phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}")


@dataclass(frozen=True)
class HandSample:
    q_rad: np.ndarray  # SDK/cfg order, 22
    dq_rad_s: np.ndarray  # SDK/cfg order, 22
    palm_twist: np.ndarray  # palm-frame linear xyz, angular xyz
    sdk_f6_xyz_N: np.ndarray  # SDK channel order, 5x3, elastomer frame
    hand_time_s: float  # time.monotonic()
    tactile_time_s: np.ndarray  # SDK channel order, 5, time.monotonic()
    wrist_time_s: float  # time.monotonic()


class ClusterStudentDeploy:
    """Build one 8-frame observation and produce one absolute 22-joint target.

    Caller controls the wrist separately. No object state enters this policy.
    `step` computes a target; it never transmits an actuator command.
    """

    def __init__(
        self, checkpoint: str | Path, *, device: str = "cpu", urdf: str | Path | None = None
    ):
        self.policy = C0CommandRuntime(str(checkpoint), device=device)
        if self.policy.num_grasps not in (5, 6):
            raise ValueError("This deploy interface expects a five- or six-command student")
        self.fk = TipFrameFK(urdf)
        self.command: HandCommand | None = None

    def set_command(self, grasp_id: int, phase: str):
        command = HandCommand(grasp_id, phase.upper())
        if command.grasp_id >= self.policy.num_grasps:
            raise ValueError(f"This checkpoint accepts grasp_id 0..{self.policy.num_grasps - 1}")
        if self.command is None or self.command.grasp_id != command.grasp_id:
            self.policy.reset()
        self.command = command

    def reset(self):
        self.policy.reset()
        self.command = None

    def step(self, sample: HandSample, *, now_s: float | None = None) -> np.ndarray:
        if self.command is None:
            raise RuntimeError("Set a grasp command before inference")
        now = time.monotonic() if now_s is None else float(now_s)
        if not np.isfinite(sample.wrist_time_s) or not 0 <= now - sample.wrist_time_s <= 0.25:
            raise ValueError("Wrist state is stale or timestamp is in the future")
        q = np.asarray(sample.q_rad, np.float32)
        target = self.policy.step_real(
            q,
            sample.dq_rad_s,
            sample.palm_twist,
            sample.sdk_f6_xyz_N,
            self.fk.rotations(q),
            self.command.grasp_id,
            self.command.phase,
            now_s=now,
            hand_time_s=sample.hand_time_s,
            tactile_time_s=sample.tactile_time_s,
        )
        target = np.clip(target, REAL_LIMITS[:, 0], REAL_LIMITS[:, 1]).astype(np.float32)
        if np.max(np.abs(target - q)) > 1.5:
            raise ValueError("Clamped hand target exceeds 1.5 rad from measured q")
        self.policy.previous_target = target.copy()
        return target
