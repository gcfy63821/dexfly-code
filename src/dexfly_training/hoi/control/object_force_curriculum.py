"""Short, mass-scaled object pushes during Tracking teacher training."""

import torch

from .spatial_augmentation import spatial_curriculum_scale


class ObjectForceCurriculum:
    def __init__(self, env, command, config):
        self.env = env
        self.command = command
        self.object = env.scene["object"]
        self.config = config
        self.device = env.device
        self.count = env.num_envs
        self.acceleration = float(config["max_acceleration_m_s2"])
        self.probability = float(config["event_probability_per_step"])
        self.duration = int(config["duration_steps"])
        self.min_age = int(config.get("min_episode_steps", 0))
        self.min_phase = int(config.get("minimum_phase", 0))
        if not (
            self.acceleration > 0
            and 0 < self.probability <= 1
            and self.duration > 0
            and self.min_age >= 0
            and 0 <= self.min_phase <= 3
        ):
            raise ValueError("Invalid object force curriculum")
        self.remaining = torch.zeros(self.count, dtype=torch.long, device=self.device)
        self.fired = torch.zeros(self.count, dtype=torch.bool, device=self.device)
        self.age = torch.zeros(self.count, dtype=torch.long, device=self.device)
        self.previous_episode_length = env.episode_length_buf.clone()
        self.force = torch.zeros(self.count, 3, device=self.device)
        self.zero_torque = torch.zeros(self.count, 1, 3, device=self.device)
        self.mass = self._read_mass()
        self.triggers_since_log = torch.zeros((), dtype=torch.long, device=self.device)
        self.last_logged_step = -1

    def _read_mass(self):
        mass = self.object.root_physx_view.get_masses().sum(-1).to(self.device)
        if (
            mass.shape != (self.count,)
            or not bool(torch.isfinite(mass).all())
            or not bool((mass > 0).all())
        ):
            raise ValueError("Object masses must be finite and positive")
        return mass

    def before_step(self):
        step = int(self.env.common_step_counter)
        current_length = self.env.episode_length_buf
        reset = current_length < self.previous_episode_length
        self.remaining[reset] = 0
        self.fired[reset] = False
        self.force[reset] = 0
        self.age[reset] = 0
        self.age += 1
        self.previous_episode_length.copy_(current_length)
        if step % 16 == 0:
            self.mass = self._read_mass()
        scale = spatial_curriculum_scale(
            step + int(self.config.get("curriculum_offset_steps", 0)),
            int(self.config.get("curriculum_start_steps", 0)),
            int(self.config.get("curriculum_ramp_steps", 0)),
        )
        eligible = (
            self.command.object_present.bool()
            & (self.command.phase >= self.min_phase)
            & (self.age >= self.min_age)
            & ~self.fired
        )
        new = eligible & (torch.rand(self.count, device=self.device) < self.probability * scale)
        direction = torch.randn(self.count, 2, device=self.device)
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        strength = (
            self.mass
            * self.acceleration
            * scale
            * (0.5 + 0.5 * torch.rand(self.count, device=self.device))
        )
        self.force[new, :2] = direction[new] * strength[new, None]
        self.remaining[new] = self.duration
        self.fired |= new
        self.triggers_since_log += new.sum()
        active = self.remaining > 0
        self.force[~active] = 0
        self.object.set_external_force_and_torque(
            self.force[:, None, :], self.zero_torque, is_global=True
        )
        self.remaining[active] -= 1
        if step > 0 and step % 1024 == 0 and step != self.last_logged_step:
            print(
                f"[ObjectForce] step={step} scale={scale:.3f} "
                f"events={int(self.triggers_since_log)} max_accel={self.acceleration:.2f}m/s2",
                flush=True,
            )
            self.triggers_since_log.zero_()
            self.last_logged_step = step


def install_object_force_curriculum(wrapped, env, command, config):
    """Inject forces immediately before each simulator step in the existing runner."""
    curriculum = ObjectForceCurriculum(env, command, config)
    original_step = wrapped.step

    def disturbed_step(actions):
        curriculum.before_step()
        return original_step(actions)

    wrapped.step = disturbed_step
    return curriculum
