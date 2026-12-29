"""Student curricula used for desired-q distillation and retention PPO."""

from copy import deepcopy


def student_stage(settings):
    stage = deepcopy(settings["stage"])
    stage.pop("button_teacher", None)
    stage.update(
        grasp_library=None, schedule_ratios=[1.0, 0.0, 0.0], real_hand_joint_limits=True
    )
    # The student runs started earlier on both ramps than the frozen teacher.
    for key, offset in (("wrist_offset", 3200), ("spatial_augmentation", 35200)):
        if stage.get(key):
            stage[key]["curriculum_offset_steps"] = offset
    return stage


def grasp_curriculum(cfg, step, progress):
    """Set reset amplitudes by sweep progress, independent of rollout duration."""
    if not 0 <= progress <= 1:
        raise ValueError("Expected progress in [0, 1]")
    scales = {}
    for name, start in (("wrist_offset", 0.10), ("spatial", 35200 / 48000)):
        prefix = name + "_curriculum_"
        ramp = getattr(cfg, prefix + "ramp_steps")
        if not ramp:
            continue
        target = round(ramp * (start + (1 - start) * progress))
        offset = getattr(cfg, prefix + "start_steps") + target - step
        setattr(cfg, prefix + "offset_steps", offset)
        scales[name + "_scale"] = target / ramp
    return scales
