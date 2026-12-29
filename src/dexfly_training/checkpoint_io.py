"""Read current and previously released teacher checkpoints."""

import json

import yaml


def _tracking_options(options):
    if "sonic" in options:
        options["tracking"] = options.pop("sonic")
    return options


def teacher_settings(checkpoint):
    settings = json.loads((checkpoint.parent / "params/hand_motion.json").read_text())
    _tracking_options(settings["stage"])
    if settings.get("architecture") == "hand_hoi_sonic_v1":
        settings["architecture"] = "hand_hoi_tracking_v1"
    elif settings.get("architecture") == "system0_v1_structured":
        settings["architecture"] = "control_structured"
    return settings


def teacher_agent(checkpoint):
    agent = yaml.safe_load((checkpoint.parent / "params/agent.yaml").read_text())
    _tracking_options(agent["policy"])
    return agent


def upgrade_teacher_metadata(data):
    """Translate saved field names without modifying any weight tensors."""
    if data.get("sonic_schema") == "hand_hoi_sonic_robot_v1":
        data["tracking_schema"] = "hand_hoi_tracking_robot_v1"
        for key in ("config", "completed_updates"):
            if "sonic_" + key in data:
                data["tracking_" + key] = data.pop("sonic_" + key)
        del data["sonic_schema"]
