"""Terminations for the hand-local task."""

from __future__ import annotations

import torch
from isaaclab.envs import ManagerBasedRLEnv


def _cmd(env, name):
    return env.command_manager.get_term(name)


def reference_exhausted(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """End when the played reference runs out.

    A frozen reference past its end is not a target the teacher ever saw, and
    training on it fits the policy to extrapolation. Measured on this repo's
    previous task, that regime covered ~92% of distillation steps before it was
    caught.
    """
    return _cmd(env, command_name).at_last_frame


def object_dropped(env: ManagerBasedRLEnv, command_name: str, margin: float = 0.05) -> torch.Tensor:
    """Object fell below where it started, by more than `margin`."""
    cmd = _cmd(env, command_name)
    z = cmd.object.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return z < (cmd.ref_object_pos[cmd.env_episode, 0, 2] - margin)
