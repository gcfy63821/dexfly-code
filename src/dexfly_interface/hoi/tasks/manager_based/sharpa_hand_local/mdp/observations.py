"""Observations for the hand-local task, split by what a deployment can read.

v0.5 §2.3. Three tiers, and the split is a hard criterion rather than a naming
convention: `hand` and `wrist_ctx` are readable on hardware, `object` depends on
a perception module, and anything privileged stays out of the actor entirely.
"""

from __future__ import annotations

import torch
from isaaclab.envs import ManagerBasedEnv


def _cmd(env, name):
    return env.command_manager.get_term(name)


def hand_joint_pos(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """(E, 22) finger angles. Readable from the real hand's encoders."""
    cmd = _cmd(env, command_name)
    return cmd.robot.data.joint_pos[:, cmd.hand_ids]


def hand_joint_vel(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    cmd = _cmd(env, command_name)
    return cmd.robot.data.joint_vel[:, cmd.hand_ids]


def wrist_context(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """(E, 12) wrist joint positions and velocities.

    Context, not an action. On hardware this comes from the arm's FK, which is
    why it is a separate group from `hand`: the two have different failure modes
    and a deployment may have one without the other.
    """
    cmd = _cmd(env, command_name)
    return torch.cat(
        [
            cmd.robot.data.joint_pos[:, cmd.wrist_ids],
            cmd.robot.data.joint_vel[:, cmd.wrist_ids],
        ],
        dim=-1,
    )


def object_pose_in_wrist(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """(E, 7) object pose relative to the hand root.

    Relative, because that is what a palm-mounted or wrist-mounted sensor would
    give and what the grasp actually depends on. A world-frame object pose would
    additionally encode where the hand is, which the policy has no business
    inferring from the object.
    """
    cmd = _cmd(env, command_name)
    from isaaclab.utils.math import subtract_frame_transforms

    root_idx = cmd.robot.body_names.index(f"{cmd.cfg.side}_hand_C_MC")
    wrist_pos = cmd.robot.data.body_pos_w[:, root_idx]
    wrist_quat = cmd.robot.data.body_quat_w[:, root_idx]
    pos, quat = subtract_frame_transforms(
        wrist_pos, wrist_quat, cmd.object.data.root_pos_w, cmd.object.data.root_quat_w
    )
    return torch.cat([pos, quat], dim=-1)


def contact_forces(env: ManagerBasedEnv, sensor_names: list[str]) -> torch.Tensor:
    """(E, 5) per-pad contact force against the object, in newtons."""
    out = []
    for name in sensor_names:
        matrix = env.scene[name].data.force_matrix_w
        if matrix is None:
            raise RuntimeError(f"{name} exposes no force matrix; its filter did not resolve")
        out.append(matrix[:, 0, 0, :].norm(dim=-1, keepdim=True))
    return torch.cat(out, dim=-1)


def hand_reference(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """(E, 22) the pose the reference ACHIEVED. Where the hand should be."""
    return _cmd(env, command_name).hand_reference


def hand_reference_command(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """(E, 22) the command the reference SENT. What the policy should emit.

    Both are given, because they are different quantities and the policy needs
    both: the achieved pose is what the reward scores, the command is what the
    action space actually is. They differ by the servo lag that carries the grip
    force -- 0.096 rad averaged over the grasp, 0.405 rad on `thumb_IP`.

    Leaving this out is not neutral. When the observation carried only the
    command, the policy tracked it to 0.059 rad; when the reference was split
    and the observation kept only the achieved pose, the policy was left having
    to infer a 22-dimensional offset it could not see, and after 680 iterations
    its tracking error sat at 0.385 rad -- indistinguishable from the 0.357 a
    zero-action policy reaches by simply letting go.
    """
    return _cmd(env, command_name).hand_command


def phase_onehot(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """(E, 4) reach / close / lift / hold. Sparse command, P3."""
    return _cmd(env, command_name).phase_onehot


def grasp_seed(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """(E, 22) which grasp to use, held constant through the episode.

    This is the whole point of P3's command: a caller can say WHICH grasp
    without saying how to execute it. It is the reference's hand pose at
    lift-off, so it is a pose the demonstration actually reached, but it
    carries no timing and no approach.
    """
    return _cmd(env, command_name).grasp_seed


def target_height(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """(E, 1) how high to lift, in metres."""
    return _cmd(env, command_name).target_height


def hand_pose_target(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """(E,22) caller-supplied joint pose, generated from reference in training."""
    return _cmd(env, command_name).hand_pose_target


def interface_command(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    cmd = _cmd(env, command_name)
    if cmd.cfg.interface == "skill_id":
        return torch.nn.functional.one_hot(cmd.interface_payload("skill_id"), 3).float()
    if cmd.cfg.interface == "fingertips":
        mask = cmd.interface_payload("fingertip_mask")
        tips = cmd.interface_payload("fingertips") * mask[..., None]
        roles = torch.nn.functional.one_hot(cmd.interface_payload("finger_roles"), 2).float()
        roles *= mask[..., None]
        return torch.cat([tips, mask[..., None].float(), roles], dim=-1).flatten(1)
    if cmd.cfg.interface == "contact":
        mask = cmd.interface_payload("contact_mask")
        points = cmd.interface_payload("contact_points") * mask[..., None]
        normals = cmd.interface_payload("contact_normals") * mask[..., None]
        return torch.cat([points, normals, mask[..., None].float()], dim=-1).flatten(1)
    raise ValueError(f"not a spatial/skill interface: {cmd.cfg.interface}")
