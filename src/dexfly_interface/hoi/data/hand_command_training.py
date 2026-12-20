"""Train-pose command sampling, independent of simulator and observation groups."""

import torch


class CommandMotionSampler:
    def __init__(self, motions, lengths, achieved_poses=None, achieved_probability=0.0):
        self.motions = motions
        self.lengths = lengths
        if not 0 <= achieved_probability <= 1:
            raise ValueError("achieved pose probability must be between zero and one")
        if achieved_probability and (
            achieved_poses is None
            or achieved_poses.ndim != 2
            or achieved_poses.shape[1] != motions.shape[-1]
            or not len(achieved_poses)
            or not torch.isfinite(achieved_poses).all()
        ):
            raise ValueError("achieved command sampling needs finite matching poses")
        self.achieved_poses = achieved_poses
        self.achieved_probability = achieved_probability

    def sample(self, count):
        ids = torch.randint(len(self.motions), (count,), device=self.motions.device)
        steps = (torch.rand(count, device=self.motions.device) * self.lengths[ids]).long()
        sampled = self.motions[ids, steps]
        if self.achieved_probability:
            achieved = self.achieved_poses[
                torch.randint(len(self.achieved_poses), (count,), device=self.motions.device)
            ]
            selected = torch.rand(count, device=self.motions.device) < self.achieved_probability
            sampled = torch.where(selected[:, None], achieved, sampled)
        return sampled

    def sequence(self, initial, steps, transition_steps, hold_steps):
        if transition_steps < 1 or hold_steps < 1 or steps < 2:
            raise ValueError("positive transition/hold and at least two samples required")
        commands = initial[:, None, :].expand(-1, steps, -1).clone()
        start = initial
        index = 0
        while index < steps:
            end = self.sample(len(initial))
            n = min(transition_steps, steps - index)
            phase = (
                torch.arange(1, n + 1, device=initial.device, dtype=initial.dtype)
                / transition_steps
            )
            commands[:, index : index + n] = (
                start[:, None] + phase[None, :, None] * (end - start)[:, None]
            )
            index += n
            n = min(hold_steps, steps - index)
            commands[:, index : index + n] = end[:, None]
            index += n
            start = end
        # Keep a full terminal window plus its observation-only final sample.
        terminal = max(1, steps - hold_steps - 1)
        commands[:, terminal:] = commands[:, terminal - 1 : terminal]
        return commands


def train_failure_sampling_weights(report, keys):
    """Give failed train episodes three times the sampling weight of successes."""
    if report.get("split") != "train":
        raise ValueError("failure sampling requires a train report")
    outcomes = {key: [] for key in keys}
    for episode in report["episodes"]:
        key = episode["sequence"]
        if key not in outcomes:
            raise ValueError("failure report contains a sequence outside training data")
        outcome = episode["fingertip_hold_success"]
        if not isinstance(outcome, bool):
            raise ValueError("failure report needs boolean fingertip success labels")
        outcomes[key].append(outcome)
    if any(not values for values in outcomes.values()):
        raise ValueError("failure report must cover all training sequences")
    return torch.tensor(
        [1 + 2 * (1 - sum(outcomes[key]) / len(outcomes[key])) for key in keys], dtype=torch.float32
    )


def feedback_tip_command(target, measured, enabled):
    """Training command perturbation matching the public feedback agent."""
    if (
        target.shape != measured.shape
        or target.ndim != 3
        or target.shape[1:] != (5, 3)
        or enabled.shape != (len(target),)
    ):
        raise ValueError("Feedback tip commands require matching (N,5,3) targets and an (N,) mask")
    corrected = target + 0.5 * (target - measured)
    return torch.where(enabled[:, None, None], corrected, target)


def recovery_dynamic_tensors(arrays, starts, device):
    """Optional measured velocity and executed control for absolute-servo recovery."""
    names = ("initial_joint_velocity_rad_s", "initial_previous_action")
    present = [name in arrays for name in names]
    if any(present) and not all(present):
        raise ValueError("dynamic recovery requires both measured velocity and previous control")
    if not any(present):
        return None, None
    values = [torch.as_tensor(arrays[name], device=device, dtype=torch.float32) for name in names]
    if any(value.shape != starts.shape or not torch.isfinite(value).all() for value in values):
        raise ValueError("dynamic recovery fields must be finite and match joint positions")
    if values[1].abs().max() > 1:
        raise ValueError("previous executed controls must be bounded")
    return tuple(values)
