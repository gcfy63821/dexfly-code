"""Map public fingertip commands to nearby joint goals for the common teacher.

Only measured joints and the palm-frame fingertip command are read. The seed
chooses a local IK branch and does not impose an additional joint trajectory.
"""

import torch

from .hand_fk import HandFK


class FingertipJointCompiler:
    def __init__(
        self,
        metadata,
        device="cpu",
        iterations=8,
        jacobian_method="finite_difference",
        backtracking=False,
    ):
        self.device = device
        self.fk = HandFK(device)
        self.iterations = iterations
        if jacobian_method not in ("finite_difference", "analytical"):
            raise ValueError("unknown fingertip Jacobian method")
        self.jacobian_method = jacobian_method
        self.backtracking = backtracking
        scale = torch.tensor(metadata["action_scale"], device=device)
        offset = torch.tensor(metadata["action_offset"], device=device)
        self.lower = offset - scale
        self.upper = offset + scale
        self.perturbations = torch.cat(
            (torch.zeros(1, 22, device=device), torch.eye(22, device=device) * 0.001)
        )
        self.identity = torch.eye(15, device=device)

    @torch.inference_mode()
    def __call__(self, seed, target, target_mask=None):
        seed = torch.as_tensor(seed, device=self.device, dtype=torch.float32)
        target = torch.as_tensor(target, device=self.device, dtype=torch.float32)
        if seed.ndim != 2 or seed.shape[1] != 22 or target.shape != (len(seed), 5, 3):
            raise ValueError("compiler needs seed(batch,22) and target(batch,5,3)")
        if not torch.isfinite(seed).all() or not torch.isfinite(target).all():
            raise ValueError("compiler inputs must be finite")
        if target_mask is None:
            mask = torch.ones(len(seed), 5, 3, device=self.device, dtype=seed.dtype)
        else:
            mask = torch.as_tensor(target_mask, device=self.device)
            if mask.dtype != torch.bool or mask.shape != (len(seed), 5):
                raise ValueError("target mask must be boolean(batch,5)")
            mask = mask.unsqueeze(-1).expand(-1, -1, 3).to(seed.dtype)
        weights = mask.flatten(1)
        q = seed.clamp(self.lower, self.upper)
        for _ in range(self.iterations):
            if self.jacobian_method == "analytical":
                positions, jac = self.fk.with_jacobian(q)
            else:
                perturbed = self.fk((q[:, None, :] + self.perturbations).reshape(-1, 22)).reshape(
                    len(q), 23, 5, 3
                )
                jac = ((perturbed[:, 1:] - perturbed[:, :1]) / 0.001).flatten(2).transpose(1, 2)
                positions = perturbed[:, 0]
            jac = jac * weights.unsqueeze(-1)
            error = (target - positions).flatten(1) * weights
            delta = jac.transpose(1, 2) @ torch.linalg.solve(
                jac @ jac.transpose(1, 2) + 0.003**2 * self.identity, error[:, :, None]
            )
            old = error.square().sum(-1)
            step = delta.squeeze(-1).clamp(-0.25, 0.25)
            accepted = torch.zeros(len(q), device=self.device, dtype=torch.bool)
            for fraction in (1.0, 0.5, 0.25, 0.125) if self.backtracking else (1.0,):
                proposed = (q + step * fraction).clamp(self.lower, self.upper)
                new = ((self.fk(proposed) - target) * mask).square().sum((1, 2))
                take = (new <= old) & ~accepted
                q = torch.where(take[:, None], proposed, q)
                accepted |= take
                if bool(accepted.all()):
                    break
        return q


class FingertipSeedCache:
    """Reuse an internally compiled advisory seed for identical current targets.

    Explicit caller-provided joint advice is outside this cache. Goal changes
    and resets trigger a new compilation; measured-state policy feedback stays
    active even while the advisory seed is reused.
    """

    def __init__(self, compiler):
        self.compiler = compiler
        self.targets = self.seeds = self.valid = None

    @torch.inference_mode()
    def reset(self, indices=None):
        if self.valid is not None:
            self.valid[slice(None) if indices is None else indices] = False

    @torch.inference_mode()
    def __call__(self, seed, target):
        if self.targets is None:
            self.targets = target.clone()
            self.seeds = seed.clone()
            self.valid = torch.zeros(len(target), device=target.device, dtype=torch.bool)
        if (
            target.shape != self.targets.shape
            or seed.shape != self.seeds.shape
            or target.device != self.targets.device
        ):
            raise ValueError("seed cache batch shape and device must stay unchanged")
        changed = ~self.valid | (target != self.targets).any(dim=(1, 2))
        if changed.any():
            self.seeds[changed] = self.compiler(seed[changed], target[changed])
            self.targets[changed] = target[changed]
            self.valid[changed] = True
        return self.seeds.clone()


class FingertipContinuationCompiler:
    """Warm-start IK with previous advice only for nearby current commands.

    New episodes and command jumps use the supplied public geometry seed.
    The current target is always re-solved; previous advice is not a constraint.
    """

    def __init__(self, compiler, max_target_change_m=0.005):
        if not 0 < max_target_change_m < float("inf"):
            raise ValueError("continuation distance must be finite and positive")
        self.compiler = compiler
        self.max_target_change_m = max_target_change_m
        self.targets = self.seeds = self.valid = None

    @torch.inference_mode()
    def reset(self, indices=None):
        if self.valid is not None:
            self.valid[slice(None) if indices is None else indices] = False

    @torch.inference_mode()
    def __call__(self, seed, target):
        if self.targets is None:
            self.targets = target.clone()
            self.seeds = seed.clone()
            self.valid = torch.zeros(len(target), device=target.device, dtype=torch.bool)
        if (
            target.shape != self.targets.shape
            or seed.shape != self.seeds.shape
            or target.device != self.targets.device
        ):
            raise ValueError("continuation batch shape and device must stay unchanged")
        nearby = (target - self.targets).norm(dim=-1).amax(dim=-1) <= self.max_target_change_m
        initial = torch.where((self.valid & nearby)[:, None], self.seeds, seed)
        compiled = self.compiler(initial, target)
        self.targets.copy_(target)
        self.seeds.copy_(compiled)
        self.valid[:] = True
        return compiled.clone()
