"""Measured R/L Sharpa hand mapping for the joint-prompt student.

Coordinates and slices are documented in symmetry_mapping.yaml. The input is
the raw student observation after tactile_proprio_frame/grasp_observation and
before the actor; that pipeline does not fit a learned normalizer.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch


class HandSymmetry:
    def __init__(self, mapping_path: str | Path, device: str | torch.device = "cpu"):
        self.path = Path(mapping_path)
        self.mapping = json.loads(self.path.read_text())  # JSON is valid YAML.
        m = self.mapping
        self.device = torch.device(device)
        self.A = self._tensor(m["joint_matrix"])
        self.b = self._tensor(m["joint_offset_rad"])
        self.M = self._tensor(m["world_reflection"])
        self.p0 = self._tensor(m["world_plane_point_m"])
        self.C_palm = self._tensor(m["palm_local_reflection"])
        self.C_tip = self._tensor(m["sensor_local_reflection"])
        self.scale_r = self._tensor(m["action"]["right_scale_rad"])
        self.offset_r = self._tensor(m["action"]["right_offset_rad"])
        self.scale_l = self._tensor(m["action"]["left_scale_rad"])
        self.offset_l = self._tensor(m["action"]["left_offset_rad"])
        if self.A.shape != (22, 22) or self.C_tip.shape != (5, 3, 3):
            raise ValueError("Invalid measured joint/sensor mapping dimensions")
        torch.testing.assert_close(self.A @ self.A.T, torch.eye(22, device=self.device), atol=1e-6, rtol=0)
        torch.testing.assert_close(self.M @ self.M.T, torch.eye(3, device=self.device), atol=1e-6, rtol=0)

    def _tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    @staticmethod
    def _mat(v, matrix):
        return torch.matmul(v, matrix.transpose(-1, -2))

    def mirror_joint(self, q, inverse=False, delta=False):
        q = torch.as_tensor(q)
        if q.shape[-1] != 22:
            raise ValueError("Expected 22 joint values")
        A, b = self.A.to(q), self.b.to(q)
        return self._mat(q - (b if inverse and not delta else 0), A.T if inverse else A) + (b if not inverse and not delta else 0)

    def mirror_action_R_to_L(self, action):
        action = torch.as_tensor(action)
        target = action * self.scale_r.to(action) + self.offset_r.to(action)
        mapped = self.mirror_joint(target)
        return (mapped - self.offset_l.to(action)) / self.scale_l.to(action)

    def mirror_action_L_to_R(self, action):
        action = torch.as_tensor(action)
        target = action * self.scale_l.to(action) + self.offset_l.to(action)
        mapped = self.mirror_joint(target, inverse=True)
        return (mapped - self.offset_r.to(action)) / self.scale_r.to(action)

    def _obs(self, obs, inverse):
        obs = torch.as_tensor(obs)
        if obs.shape[-1] != 129 or obs.shape[-2] != 8:
            raise ValueError("Expected raw H8x129 observation")
        out = obs.clone()
        out[..., 0:22] = self.mirror_joint(obs[..., 0:22], inverse=inverse)
        out[..., 22:44] = self.mirror_joint(obs[..., 22:44], inverse=inverse, delta=True)
        fn = self.mirror_action_L_to_R if inverse else self.mirror_action_R_to_L
        out[..., 44:66] = fn(obs[..., 44:66])
        C = self.C_palm.to(obs)
        out[..., 66:69] = self._mat(obs[..., 66:69], torch.linalg.inv(C) if inverse else C)
        out[..., 69:72] = self._mat(obs[..., 69:72], -torch.linalg.inv(C) if inverse else -C)
        C = self.C_tip.to(obs)
        tip = obs[..., 72:87].reshape(*obs.shape[:-1], 5, 3)
        tip_map = torch.linalg.inv(C) if inverse else C
        out[..., 72:87] = torch.einsum("...fi,fji->...fj", tip, tip_map).reshape(*obs.shape[:-1], 15)
        out[..., 87:102] = self._mat(obs[..., 87:102].reshape(*obs.shape[:-1], 5, 3),
                                     torch.linalg.inv(self.C_palm.to(obs)) if inverse else self.C_palm.to(obs)).reshape(*obs.shape[:-1], 15)
        # 102:107 are validity bits; history order is unchanged.
        out[..., 107:129] = fn(obs[..., 107:129])
        return out

    def mirror_obs_R_to_L(self, obs):
        return self._obs(obs, False)

    def mirror_obs_L_to_R(self, obs):
        return self._obs(obs, True)

    def mirror_state(self, state, inverse=False):
        """Mirror explicit world state fields; env origins must be removed first."""
        result = dict(state)
        M, p0 = self.M, self.p0
        for key in ("wrist_pos_w", "object_pos_w", "tip_pos_w"):
            if key in state:
                v = torch.as_tensor(state[key]); result[key] = self._mat(v - p0.to(v), M.to(v)) + p0.to(v)
        for key in ("wrist_linear_velocity_w", "object_linear_velocity_w", "force_w"):
            if key in state:
                v = torch.as_tensor(state[key]); result[key] = self._mat(v, M.to(v))
        for key in ("wrist_angular_velocity_w", "object_angular_velocity_w", "torque_w"):
            if key in state:
                v = torch.as_tensor(state[key]); result[key] = -self._mat(v, M.to(v))
        if "joint_q" in state:
            result["joint_q"] = self.mirror_joint(state["joint_q"], inverse=inverse)
        if "joint_dq" in state:
            result["joint_dq"] = self.mirror_joint(state["joint_dq"], inverse=inverse, delta=True)
        for key, local in (("wrist_rot_w", self.C_palm), ("object_rot_w", self.M)):
            if key in state:
                R = torch.as_tensor(state[key])
                C = local.to(R)
                result[key] = self.M.to(R) @ R @ (torch.linalg.inv(C) if inverse else C)
        for key, local in (("wrist_quat_wxyz", self.C_palm), ("object_quat_wxyz", self.M)):
            if key in state:
                from scipy.spatial.transform import Rotation
                import numpy as np
                q = torch.as_tensor(state[key])
                arr = q.detach().cpu().numpy()
                R = Rotation.from_quat(arr[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(*arr.shape[:-1], 3, 3)
                C = local.cpu().numpy()
                mirrored = self.M.cpu().numpy() @ R @ (np.linalg.inv(C) if inverse else C)
                quat = Rotation.from_matrix(mirrored.reshape(-1, 3, 3)).as_quat()[..., [3, 0, 1, 2]].reshape(arr.shape)
                result[key] = torch.as_tensor(quat, device=q.device, dtype=q.dtype)
        return result

    def mirror_reference(self, reference, inverse=False):
        """Mirror a raw quick_hoi NPZ dictionary; poses use proper M R M."""
        result = dict(reference)
        M = self.M.cpu().numpy().astype("float64")
        import numpy as np
        for key in ("world_palm_reference_SE3", "world_object_reference_SE3"):
            if key in result:
                T = np.asarray(result[key]).copy()
                T[:, :3, :3] = M @ T[:, :3, :3] @ M
                T[:, :3, 3] = (T[:, :3, 3] - self.p0.cpu().numpy()) @ M.T + self.p0.cpu().numpy()
                result[key] = T
        for key in ("joint_reference_rad", "source_joint_position_target_hand"):
            if key in result:
                v = torch.as_tensor(np.asarray(result[key]).copy()); result[key] = self.mirror_joint(v, inverse=inverse).numpy()
        if "source_action_hand" in result:
            v = torch.as_tensor(np.asarray(result["source_action_hand"]).copy())
            result["source_action_hand"] = self.mirror_joint(v, inverse=inverse, delta=True).numpy()
        if "source_tactile_force_palm_N" in result:
            C = self.C_palm.cpu().numpy()
            result["source_tactile_force_palm_N"] = np.asarray(result["source_tactile_force_palm_N"]) @ (np.linalg.inv(C) if inverse else C).T
        if "source_object_force_world_N" in result:
            result["source_object_force_world_N"] = np.asarray(result["source_object_force_world_N"]) @ M.T
        if "joint_names" in result:
            right = self.mapping["right_joint_names"]
            left = self.mapping["left_joint_names"]
            pairs = dict(zip(left, right)) if inverse else dict(zip(right, left))
            result["joint_names"] = np.asarray([pairs[str(name)] for name in result["joint_names"]])
        return result
