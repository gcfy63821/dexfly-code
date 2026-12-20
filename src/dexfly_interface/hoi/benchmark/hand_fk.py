"""Batched differentiable fingertip FK in the palm frame, without Isaac."""

import torch

from dexfly_interface.hoi.robots.constants import (
    fingertip_body_names,
    hand_joint_names,
)
from dexfly_interface.hoi.utils.kinematics import parse_urdf


class HandFK:
    def __init__(self, device="cpu", dtype=torch.float32, side="right"):
        if side not in ("left", "right"):
            raise ValueError(side)
        self.side = side
        from ..assets import GENERATED_DIR

        urdf = GENERATED_DIR / f"{side}_sharpa_floating.urdf"
        self.base, self.tree = parse_urdf(str(urdf))
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("FK supports float32 or float64")
        self.dtype = dtype
        self.device = device
        self.indices = {name: i for i, name in enumerate(hand_joint_names(side))}
        self.identity = torch.eye(4, device=device, dtype=dtype)
        self.identity3 = torch.eye(3, device=device, dtype=dtype)
        self.origins = {}
        self.rotations = {}
        self.axes = {}
        for parent, children in self.tree.items():
            for child, origin, axis, _kind, name in children:
                self.origins[child] = torch.tensor(origin, device=device, dtype=self.dtype)
                if name in self.indices:
                    a = torch.tensor(axis, device=device, dtype=self.dtype)
                    self.axes[name] = a / a.norm()
                    x, y, z = (a / a.norm()).unbind()
                    zero = x * 0
                    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
                    self.rotations[name] = (skew, skew @ skew)
        self.axes_tensor = torch.stack([self.axes[name] for name in self.indices])
        ancestors = {self.base: []}
        stack = [self.base]
        while stack:
            parent = stack.pop()
            for child, _, _, _, name in self.tree.get(parent, []):
                ancestors[child] = ancestors[parent] + ([name] if name in self.indices else [])
                stack.append(child)
        self.finger_joint_mask = torch.tensor(
            [
                [name in ancestors[tip] for name in self.indices]
                for tip in fingertip_body_names(self.side)
            ],
            device=device,
        )

    def __call__(self, q):
        return self._forward(q, False)

    def with_jacobian(self, q):
        """Return palm-frame positions and their exact (batch,15,22) Jacobian."""
        return self._forward(q, True)

    def _forward(self, q, with_jacobian):
        q, transforms, joint_frames = self._link_transforms(q, with_jacobian)
        batch = len(q)
        palm = transforms[self.side + "_hand_C_MC"]
        tips = torch.stack(
            [transforms[name][:, :3, 3] for name in fingertip_body_names(self.side)], dim=1
        )
        rotation = palm[:, :3, :3].transpose(1, 2)
        positions = torch.einsum("bij,bfj->bfi", rotation, tips - palm[:, None, :3, 3])
        if not with_jacobian:
            return positions
        frames = torch.stack([joint_frames[name] for name in self.indices], dim=1)
        axes = torch.einsum("bjik,jk->bji", frames[:, :, :3, :3], self.axes_tensor)
        origins = frames[:, :, :3, 3]
        world = torch.linalg.cross(
            axes[:, None].expand(-1, 5, -1, -1), tips[:, :, None] - origins[:, None], dim=-1
        )
        world = world * self.finger_joint_mask[None, :, :, None]
        jacobian = torch.einsum("bik,bfjk->bfij", rotation, world).reshape(batch, 15, 22)
        return positions, jacobian

    def surface_sites(self, q, links, local_points, local_normals):
        """Explicit collider-local sites and outward normals in palm frame.

        No contact is inferred from FK. Site selection and accessibility belong
        to the geometric compiler and the physical witness respectively.
        """
        q, transforms, _ = self._link_transforms(q, False)
        return self._surface_sites(q, transforms, links, local_points, local_normals)

    def _surface_sites(self, q, transforms, links, local_points, local_normals):
        points = torch.as_tensor(local_points, device=self.device, dtype=q.dtype)
        normals = torch.as_tensor(local_normals, device=self.device, dtype=q.dtype)
        if not links or points.shape != (len(links), 3) or normals.shape != points.shape:
            raise ValueError("one local point and normal per contact link required")
        if (
            not torch.isfinite(points).all()
            or not torch.isfinite(normals).all()
            or not torch.allclose(
                normals.norm(dim=-1),
                torch.ones(len(links), device=self.device, dtype=q.dtype),
                atol=1e-5,
            )
        ):
            raise ValueError("finite sites and unit outward normals required")
        if any(link not in transforms for link in links):
            raise ValueError("unknown contact link")
        frames = torch.stack([transforms[link] for link in links], dim=1)
        palm = transforms[self.side + "_hand_C_MC"]
        rotation = palm[:, :3, :3].transpose(1, 2)
        world_points = (
            torch.einsum("bfij,fj->bfi", frames[:, :, :3, :3], points) + frames[:, :, :3, 3]
        )
        world_normals = torch.einsum("bfij,fj->bfi", frames[:, :, :3, :3], normals)
        return (
            torch.einsum("bij,bfj->bfi", rotation, world_points - palm[:, None, :3, 3]),
            torch.einsum("bij,bfj->bfi", rotation, world_normals),
        )

    def link_poses(self, q, links):
        """Differentiable rigid link transforms relative to the measured palm."""
        _, transforms, _ = self._link_transforms(q, False)
        return self._relative_link_poses(transforms, links)

    def surface_sites_and_link_poses(self, q, links, local_points, local_normals, geometry_links):
        """Reuse FK while preserving the original world-to-palm arithmetic."""
        q, transforms, _ = self._link_transforms(q, False)
        points, normals = self._surface_sites(q, transforms, links, local_points, local_normals)
        return points, normals, self._relative_link_poses(transforms, geometry_links)

    def _relative_link_poses(self, transforms, links):
        if not links or any(link not in transforms for link in links):
            raise ValueError("known links required")
        palm = transforms[self.side + "_hand_C_MC"]
        inverse = torch.zeros_like(palm)
        inverse[:, :3, :3] = palm[:, :3, :3].transpose(1, 2)
        inverse[:, :3, 3] = -torch.einsum("bij,bj->bi", inverse[:, :3, :3], palm[:, :3, 3])
        inverse[:, 3, 3] = 1.0
        return inverse[:, None] @ torch.stack([transforms[link] for link in links], dim=1)

    def _link_transforms(self, q, with_jacobian):
        q = torch.as_tensor(q, device=self.device, dtype=self.dtype)
        if q.ndim != 2 or q.shape[1] != 22:
            raise ValueError("FK requires (batch, 22) joint positions")
        batch = len(q)
        identity = self.identity.expand(batch, 4, 4)
        transforms = {self.base: identity}
        joint_frames = {}
        stack = [self.base]
        while stack:
            parent = stack.pop()
            for child, _origin, _axis, kind, name in self.tree.get(parent, []):
                local = self.origins[child].expand(batch, 4, 4)
                if name in self.indices:
                    if with_jacobian:
                        joint_frames[name] = transforms[parent] @ local
                    angle = q[:, self.indices[name]]
                    skew, squared = self.rotations[name]
                    rotation = (
                        self.identity3
                        + angle.sin()[:, None, None] * skew
                        + (1 - angle.cos())[:, None, None] * squared
                    )
                    move = identity.clone()
                    move[:, :3, :3] = rotation
                    local = local @ move
                elif kind not in ("fixed", "revolute", "continuous", "prismatic"):
                    raise ValueError(f"unsupported joint {name}: {kind}")
                transforms[child] = transforms[parent] @ local
                stack.append(child)
        return q, transforms, joint_frames
