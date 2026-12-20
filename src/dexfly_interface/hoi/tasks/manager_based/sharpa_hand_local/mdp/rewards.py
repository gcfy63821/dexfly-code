"""Rewards for the hand-local task.

v0.5 §4.3 starts reference-heavy and moves weight to task/contact in Stage C.
Every term here is defined on measured state, never on the command encoding --
so the same reward can score a policy that sees a dense reference and one that
sees only a sparse command (§9.5).
"""

from __future__ import annotations

import torch
from isaaclab.envs import ManagerBasedRLEnv


def _cmd(env, name):
    return env.command_manager.get_term(name)


def hand_pose_tracking(env: ManagerBasedRLEnv, command_name: str, std: float = 0.3) -> torch.Tensor:
    """Exponential on the MEAN squared joint error, not the sum.

    A sum over 22 joints saturates the exponential to zero and takes the
    gradient with it. Measured on the first run that had a correct environment:
    mean joint error 0.38 rad gives a sum of squares of ~3.2, so
    `exp(-3.2/0.5^2) = e^-12.8 ~ 3e-6` -- the term reported 0.004 for 400
    iterations and never moved, while the policy had no signal telling it which
    direction was better.

    With the mean the same error gives `exp(-0.144/0.09) = 0.20`, which has a
    usable slope. The scale of `std` then means the same thing regardless of how
    many joints the hand has, instead of silently tightening with dimension.
    """
    cmd = _cmd(env, command_name)
    error = cmd.robot.data.joint_pos[:, cmd.hand_ids] - cmd.hand_reference
    return torch.exp(-torch.mean(error**2, dim=-1) / std**2)


def object_position_tracking(
    env: ManagerBasedRLEnv, command_name: str, std: float = 0.05
) -> torch.Tensor:
    cmd = _cmd(env, command_name)
    pos = cmd.object.data.root_pos_w - env.scene.env_origins
    error = torch.sum((pos - cmd.object_reference_pos) ** 2, dim=-1)
    return torch.exp(-error / std**2)


def object_lift(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Height above the object's own start, CAPPED at the reference's height.

    The cap is the whole point. Uncapped, this term paid linearly for altitude
    with nothing on the other side: at weight 6.0, going 1 cm above the
    reference earns 0.06, while `object_position_tracking` at std = 0.08 m
    charges only 1 - exp(-1e-4/0.0064) = 0.015 for the same centimetre. The
    trained policy did exactly what that arithmetic says -- it peaked at
    34.73 cm against a 33.32 cm reference, overshooting by 1.41 cm in all 32
    envs -- which is not reproducing the reference, it is beating it on a term
    that was never meant to be a height contest.

    Capped, altitude beyond the reference is worth nothing and the tracking
    term is left to decide what happens above it.
    """
    cmd = _cmd(env, command_name)
    start = cmd.ref_object_pos[cmd.env_episode, 0, 2]
    z = cmd.object.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    ceiling = (cmd.object_reference_pos[:, 2] - start).clamp(min=0.0)
    return torch.minimum((z - start).clamp(min=0.0), ceiling)


def contact_pattern(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_names: list[str],
    force_threshold: float = 0.5,
    excess_weight: float = 0.5,
) -> torch.Tensor:
    """How well the live contact set matches THIS reference's contact set.

    Replaces counting contacts. `contact_engagement` gave full credit for any two
    links touching, which a single fingertip grasp satisfies on every object --
    so the term said nothing about WHICH grasp, and at 99 references the policy
    collapsed onto one. Measured on the references it then failed: the reference
    loads index_PP 7.3, index_MP 11.2, middle_MP 13.7, ring_MP 15.9 steps (a
    wrap) while the policy loads those 0.0-2.4 and touches only pads. Joint
    tracking error was normal throughout -- the two hand shapes are near each
    other in joint space and far apart in contact.

    The references really do differ: over 99 of them a link is used by anywhere
    from 14% (index_PP) to 76% (thumb_elastomer), with a median of 4 links
    engaged, so no single contact set can serve them all.

    score = sum_b min(live_b, ref_b) / sum_b ref_b     -- touch where it touches
          - excess_weight * mean_b max(live_b - ref_b, 0)   -- and not elsewhere
    """
    cmd = _cmd(env, command_name)
    live = torch.stack(
        [
            (env.scene[n].data.force_matrix_w[:, 0, 0, :].norm(dim=-1) > force_threshold).float()
            for n in sensor_names
        ],
        dim=-1,
    )
    ref = cmd.contact_reference
    hit = torch.minimum(live, ref).sum(dim=-1) / ref.sum(dim=-1).clamp(min=1e-3)
    excess = (live - ref).clamp(min=0.0).mean(dim=-1)
    return (hit - excess_weight * excess).clamp(min=0.0, max=1.0)


def contact_engagement(
    env: ManagerBasedRLEnv,
    sensor_names: list[str],
    force_threshold: float = 0.5,
    required: int = 2,
) -> torch.Tensor:
    """Fraction of `required` pads touching the object, capped at 1."""
    touching = []
    for name in sensor_names:
        matrix = env.scene[name].data.force_matrix_w
        touching.append(matrix[:, 0, 0, :].norm(dim=-1) > force_threshold)
    count = torch.stack(touching, dim=-1).sum(dim=-1).float()
    return (count / required).clamp(max=1.0)


def object_pose_in_hand_tracking(
    env: ManagerBasedRLEnv, command_name: str, std: float = 0.08
) -> torch.Tensor:
    """Where the object sits RELATIVE TO THE WRIST, against the reference's own.

    v0.5 P5's second candidate fix. `hand_pose_tracking` scores the finger
    angles and `object_position_tracking` scores an absolute object position;
    neither can tell the policy to adapt when the wrist is somewhere other than
    where the reference put it. Measured on a policy trained with a perfect
    wrist, then run with 100 ms of wrist lag: finger tracking did not move at
    all (0.104 -> 0.107 rad) while the task halved (88% -> 57% of references
    lifted). Training with randomised lag recovered part of it (-> 72%) and
    the tracking error still did not move (0.112 -> 0.110), which says the
    finger-angle metric is BLIND to compensation rather than that there is
    none -- compensation can live entirely in the command-minus-achieved gap
    that carries grip force.

    This term is the metric that is not blind. Both sides are "object position
    minus the wrist's three translation joints", so they are the same quantity
    and need no frame conversion and no Euler convention:

        actual    = object position      - wrist pos joints, now
        reference = reference object pos - reference wrist pos, same frame

    Asking actual to match reference means "hold the object at the right offset
    from wherever the wrist actually is", which is satisfiable under lag,
    whereas an absolute object position is not. Position only: the object's
    orientation relative to the hand is the natural extension but needs the
    reference wrist's rotation convention, which this avoids for now.

    `std` is CALIBRATED against open-loop replay, not guessed. The term was
    checked against the reference's own behaviour before any training, because
    a reward the demonstration itself cannot satisfy is the same failure as
    scoring `hand_ctrl` instead of `hand_q`:

        at reset          term 1.000   |d_act - d_ref| 0.00 cm (all three axes)
        replay, std 0.03  term 0.567   |d_act - d_ref| 3.72 cm

    The 1.000 at reset is what establishes the formulation: the state there IS
    the reference's, so a low value would have meant a frame or index mismatch.
    The 3.72 cm is real in-hand drift, the same quantity already on record as
    "replay sits +3.25 cm off the reference in x", and it is the unsolved
    in-hand-pose gate rather than anything this term can fix.

    So 0.03 would have scored the reference 0.567 and put the whole gradient
    where replay already fails. At 0.08 -- the scale `object_position_tracking`
    already uses -- replay scores 0.805, comparable to the 0.896 that
    `hand_pose_tracking` gives the same rollout. A tracking term should rate the
    demonstration about as well as the other tracking terms do.
    """
    cmd = _cmd(env, command_name)
    wrist_now = cmd.robot.data.joint_pos[:, cmd.wrist_ids][:, :3]
    obj_now = cmd.object.data.root_pos_w - env.scene.env_origins
    d_act = obj_now - wrist_now

    frame = cmd.time_step.clamp(max=cmd.n_steps - 1)
    ref_wrist_pos = cmd.ref_wrist[cmd.env_episode, frame][:, :3]
    d_ref = cmd.object_reference_pos - ref_wrist_pos

    error = torch.sum((d_act - d_ref) ** 2, dim=-1)
    return torch.exp(-error / std**2)
