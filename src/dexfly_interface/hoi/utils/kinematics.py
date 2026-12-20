"""Minimal pure-numpy URDF forward kinematics.

Shared by ``scripts/data/prepare_motion.py`` (to derive a self-consistent body
trajectory) and ``scripts/data/check_reference_replay.py`` (to verify one). Kept free
of ``isaaclab`` so both can run without a simulator.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np


def rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def axis_angle_mat(axis: np.ndarray, q: float) -> np.ndarray:
    a = axis / (np.linalg.norm(axis) + 1e-12)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * (K @ K)


def parse_urdf(path: str):
    """-> (root_link, {parent: [(child, origin_T, axis, type)]})"""
    root = ET.parse(path).getroot()
    links = {l.get("name") for l in root.findall("link")}
    tree: dict[str, list] = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        T = np.eye(4)
        if o is not None:
            T[:3, :3] = rpy_to_mat(*[float(v) for v in o.get("rpy", "0 0 0").split()])
            T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
        a = j.find("axis")
        axis = (
            np.array([float(v) for v in a.get("xyz").split()])
            if a is not None
            else np.array([0.0, 0, 1])
        )
        tree.setdefault(j.find("parent").get("link"), []).append(
            (j.find("child").get("link"), T, axis, j.get("type"), j.get("name"))
        )
    base = (links - {c for v in tree.values() for c, *_ in v}).pop()
    return base, tree


def fk(base: str, tree: dict, q: dict[str, float]) -> dict[str, np.ndarray]:
    """Forward kinematics for a joint-name -> value mapping.

    Handles revolute/continuous (angle, radians) and prismatic (displacement,
    metres). An unknown joint type contributes only its fixed origin, which is
    correct for `fixed` and wrong for anything else -- so unknown *movable*
    types raise rather than silently freeze.

    Prismatic support is not hypothetical: the FR3 has no sliding joint, so for
    a long time this function silently treated one as fixed. The floating-wrist
    hand's three slide joints then produced a hand root pinned at its base
    height (20.00 cm every frame) while the data moved it 33 cm, which read as
    "the grasp does not reach the object" rather than as an FK bug.
    """
    out = {base: np.eye(4)}
    stack = [base]
    while stack:
        cur = stack.pop()
        for child, T0, axis, jtype, jname in tree.get(cur, []):
            T = T0.copy()
            if jtype in ("revolute", "continuous"):
                R = np.eye(4)
                R[:3, :3] = axis_angle_mat(axis, q.get(jname, 0.0))
                T = T @ R
            elif jtype == "prismatic":
                D = np.eye(4)
                D[:3, 3] = np.asarray(axis, dtype=float) * q.get(jname, 0.0)
                T = T @ D
            elif jtype not in ("fixed", None):
                raise NotImplementedError(
                    f"joint {jname!r} has unsupported type {jtype!r}; treating it as fixed "
                    "would place every downstream link wrongly without any error"
                )
            out[child] = out[cur] @ T
            stack.append(child)
    return out
