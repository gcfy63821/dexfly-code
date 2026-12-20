"""Current-state local geometry features for learned fingertip corrections."""

import torch


def local_fingertip_direction(q, target, fk, action_scale, action_offset):
    """Return bounded joint displacement / 0.1rad, without changing controls.

    Inputs are measured q and the public five-tip target in the palm frame.
    This static feature excludes contacts and actuator dynamics. It is not a
    position target or a mandatory joint constraint.
    """
    if q.ndim != 2 or q.shape[1] != 22 or target.shape != (len(q), 5, 3):
        raise ValueError("Local direction requires q(N,22) and target(N,5,3)")
    scale = torch.as_tensor(action_scale, device=q.device, dtype=q.dtype)
    offset = torch.as_tensor(action_offset, device=q.device, dtype=q.dtype)
    if scale.shape != (22,) or offset.shape != (22,) or not (scale > 0).all():
        raise ValueError("Local direction requires positive 22 actuator scales")
    with torch.no_grad():
        positions, jacobian = fk.with_jacobian(q)
        error = (target - positions).reshape(-1, 15, 1)
        system = jacobian @ jacobian.transpose(1, 2)
        system = system + 1e-4 * torch.eye(15, device=q.device, dtype=q.dtype)
        displacement = (jacobian.transpose(1, 2) @ torch.linalg.solve(system, error)).squeeze(-1)
        proposal = (q + displacement.clamp(-0.1, 0.1)).clamp(offset - scale, offset + scale)
        return (proposal - q) / 0.1
