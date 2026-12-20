"""State-only exploration in normalized actuator coordinates."""

import torch


def fingertip_nullspace_projector(fk, q, action_scale):
    """Orthogonal projector onto the local fingertip Jacobian nullspace.

    This preserves fingertip positions to first order, not through collisions
    or finite simulation steps. It uses measured joints and no reference labels.
    """
    _, jacobian = fk.with_jacobian(q)
    jacobian = jacobian * torch.as_tensor(action_scale, device=q.device)[None, None]
    _, singular, vh = torch.linalg.svd(jacobian, full_matrices=True)
    active = singular > singular[:, :1] * 1e-5
    rows = vh[:, :15] * active[:, :, None]
    identity = torch.eye(22, device=q.device, dtype=q.dtype)
    return identity - rows.transpose(1, 2) @ rows
