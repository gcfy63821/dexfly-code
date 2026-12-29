"""Sampling for grasp teacher rewards that consume instantaneous contact forces."""


def current_contacts_only(scene):
    # Isaac Lab eagerly reads PhysX at every substep for sensors with history.
    # Keep filtered sensors, physical timesteps and observation histories intact.
    changed = {}
    for name, sensor in vars(scene).items():
        if name.startswith(("grasp_", "tactile_")) and getattr(
            sensor, "history_length", 0
        ):
            changed[name] = sensor.history_length
            sensor.history_length = 0
    return changed
