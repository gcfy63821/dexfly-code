"""Sharpa right-hand feedback, joint limits and fingertip kinematics."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .hand_geometry import hand_joint_names, hand_urdf

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
JOINT_NAMES = tuple(hand_joint_names())

# The real-hand normal-mode ranges measured in the SDK/cfg joint order.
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


def palm_twist_from_world(
    palm_quat_wxyz, linear_world_m_s, angular_world_rad_s
) -> np.ndarray:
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
        raise ValueError(
            "Expected finite palm quaternion wxyz and two world-frame 3D velocities"
        )
    norm = np.linalg.norm(q)
    if abs(norm - 1) > 1e-3:
        raise ValueError("Palm quaternion must be normalized")
    qw, qx, qy, qz = q / norm
    rot = np.asarray(
        [
            [
                1 - 2 * (qy * qy + qz * qz),
                2 * (qx * qy - qz * qw),
                2 * (qx * qz + qy * qw),
            ],
            [
                2 * (qx * qy + qz * qw),
                1 - 2 * (qx * qx + qz * qz),
                2 * (qy * qz - qx * qw),
            ],
            [
                2 * (qx * qz - qy * qw),
                2 * (qy * qz + qx * qw),
                1 - 2 * (qx * qx + qy * qy),
            ],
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
            urdf = hand_urdf()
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
            children[child] = (
                parent,
                joint.attrib["name"],
                joint.attrib["type"],
                fixed,
                axis,
            )
        self.chains = []
        for finger in FINGER_NAMES:
            link = f"right_{finger}_elastomer"
            chain = []
            while link != "right_hand_C_MC":
                if link not in children:
                    raise ValueError(
                        f"{link} is not attached to right_hand_C_MC in {urdf}"
                    )
                step = children[link]
                chain.append(step)
                link = step[0]
            self.chains.append(chain[::-1])

    def rotations(self, q_rad) -> np.ndarray:
        q = np.asarray(q_rad, dtype=np.float32)
        if q.shape != (22,) or not np.isfinite(q).all():
            raise ValueError("Expected finite 22-joint Sharpa state")
        q_by_name = dict(zip(JOINT_NAMES, q, strict=True))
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
class HandSample:
    q_rad: np.ndarray  # SDK/cfg order, 22
    dq_rad_s: np.ndarray  # SDK/cfg order, 22
    palm_twist: np.ndarray  # palm-frame linear xyz, angular xyz
    sdk_f6_xyz_N: np.ndarray  # SDK channel order, 5x3, elastomer frame
    hand_time_s: float  # time.monotonic()
    tactile_time_s: np.ndarray  # SDK channel order, 5, time.monotonic()
    wrist_time_s: float  # time.monotonic()


def sharpa_sdk_f6_to_policy(f6_xyz):
    """Map the release SDK channel order to thumb,index,middle,ring,pinky."""
    force = np.asarray(f6_xyz, np.float32)
    if force.shape != (5, 3) or not np.isfinite(force).all():
        raise ValueError("Expected five finite Sharpa F6 xyz vectors in SDK order")
    return force[::-1].copy()


def real_hand_frame(
    q_rad, dq_rad_s, palm_twist, tip_force_local_N, tip_to_palm_rotation, force_valid
):
    """Build the 107D policy frame from measured real-hand quantities.

    `tip_to_palm_rotation` is five 3x3 matrices from each elastomer frame to
    the palm frame. All finger values must already follow the checkpoint's
    `joint_names` order. The runtime fills the previous-action channels.
    """
    q = np.asarray(q_rad, np.float32)
    dq = np.asarray(dq_rad_s, np.float32)
    twist = np.asarray(palm_twist, np.float32)
    force = np.asarray(tip_force_local_N, np.float32)
    rotation = np.asarray(tip_to_palm_rotation, np.float32)
    valid = np.asarray(force_valid, bool)
    if (
        q.shape != (22,)
        or dq.shape != (22,)
        or twist.shape != (6,)
        or force.shape != (5, 3)
        or rotation.shape != (5, 3, 3)
        or valid.shape != (5,)
    ):
        raise ValueError("Expected q22,dq22,palm twist6,force5x3,rotation5x3x3,valid5")
    if not all(np.isfinite(x).all() for x in (q, dq, twist, force, rotation)):
        raise ValueError("Real hand measurements must be finite")
    local = np.clip(np.where(valid[:, None], force, 0), -40, 40) / 10
    palm = np.clip(np.einsum("fij,fj->fi", rotation, force), -40, 40) / 10
    palm[~valid] = 0
    return np.concatenate(
        (
            q,
            dq,
            np.zeros(22, np.float32),
            twist,
            local.flatten(),
            palm.flatten(),
            valid.astype(np.float32),
        )
    )
