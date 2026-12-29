"""Bound learnable Gaussian action noise during teacher training."""

import math

import torch


def limit_teacher_std(algorithm, bounds):
    """Project std before rollout and after actor updates without replacing Adam parameters."""
    lower, upper = map(float, bounds)
    if not 0 < lower <= upper < math.inf:
        raise ValueError("Expected positive, finite, ordered action_std_range")
    actor = algorithm.policy
    if actor.noise_std_type == "scalar":
        parameter = actor.std
    elif actor.noise_std_type == "log":
        parameter = actor.log_std
        lower, upper = math.log(lower), math.log(upper)
    else:
        raise ValueError(f"Unknown policy noise type {actor.noise_std_type}")

    @torch.no_grad()
    def project(*_):
        parameter.clamp_(lower, upper)

    project()
    return algorithm.optimizer.register_step_post_hook(project)
