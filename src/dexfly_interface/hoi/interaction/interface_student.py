"""Four fixed grasp-command interfaces sharing the existing C GRU backbone."""

import copy

import torch
from torch import nn

PAYLOAD_WIDTH = {
    "cluster": 6,
    "joint": 22,
    "joint_contact": 37,
    "fingertip": 15,
    "fingertip_contact": 30,
    "skeleton_contact": 75,
    "staged_skeleton_contact": 75,
    "hybrid": 21,
    "masked_fingertip": 66,
}


class InterfaceStudent(nn.Module):
    def __init__(self, interface, history_length=8):
        super().__init__()
        if history_length < 1:
            raise ValueError("History length must be positive")
        self.history_length = history_length
        self.interface = interface
        self.frame_width = (
            (129 if interface == "contact_establishment_q" else 107)
            if interface in ("contact_establishment", "contact_establishment_q")
            else 107
            + PAYLOAD_WIDTH[interface]
            + (5 if interface == "staged_skeleton_contact" else 4)
        )
        self.frame = nn.Sequential(nn.Linear(self.frame_width, 192), nn.ELU())
        self.history = nn.GRU(192, 192, batch_first=True)
        self.head = nn.Sequential(nn.Linear(192, 128), nn.ELU(), nn.Linear(128, 22), nn.Tanh())

    def forward(self, history):
        if history.shape[-2:] != (self.history_length, self.frame_width):
            raise ValueError(f"Expected H{self.history_length}x{self.frame_width}")
        _, h = self.history(self.frame(history))
        return self.head(h[-1])


def initialize_interface(saved, interface, history_length=8):
    """Copy identical feedback/phase control; zero all new command columns."""
    result = copy.deepcopy(saved)
    with torch.random.fork_rng(devices=[]):
        model = InterfaceStudent(interface, history_length)
    weights = {k: v.clone() for k, v in saved["student_state_dict"].items()}
    old = weights["frame.0.weight"]
    if old.shape != (192, 117):
        raise ValueError("Initialization must be original C H8x117")
    new = old.new_zeros((192, model.frame_width))
    new[:, :107] = old[:, :107]
    if interface not in ("contact_establishment", "contact_establishment_q"):
        new[:, -4:] = old[:, -4:]
    if interface == "staged_skeleton_contact":
        new[:, -5:] = old[:, [113, 114, 114, 115, 116]]
    weights["frame.0.weight"] = new
    model.load_state_dict(weights)
    result["student_state_dict"] = weights
    result["metadata"].update(
        interface=interface,
        frame_width=model.frame_width,
        command_units="q radians; fingertips palm meters",
        fingertip_scale_m=0.1,
        fixed_command=interface not in ("masked_fingertip", "staged_skeleton_contact"),
        num_grasps=6,
    )
    if interface in ("contact_establishment", "contact_establishment_q"):
        result["metadata"].update(
            history_length=history_length,
            num_grasps=0,
            command_units=None,
            fixed_command=False,
            conditioning="handoff_q22" if interface == "contact_establishment_q" else "none",
            student_observation=f"H{history_length}x{model.frame_width} proprioception and tactile"
            + (
                " plus fixed measured handoff q"
                if interface == "contact_establishment_q"
                else " only"
            ),
        )
    if interface in (
        "joint_contact",
        "fingertip_contact",
        "skeleton_contact",
        "staged_skeleton_contact",
    ):
        result["metadata"].update(
            contact_target_order=["thumb", "index", "middle", "ring", "pinky"],
            contact_target_values={"unspecified": -1, "forbidden": 0, "required": 1},
            contact_encoding="five ternary one-hot blocks: unspecified/forbidden/required",
            contact_target_is_command=True,
        )
    if interface in ("skeleton_contact", "staged_skeleton_contact"):
        from .skeleton_command import SKELETON_LINKS

        result["metadata"].update(
            skeleton_links=SKELETON_LINKS, skeleton_frame="right_hand_C_MC", skeleton_scale_m=0.1
        )
    if interface == "staged_skeleton_contact":
        result["metadata"].update(
            stage_names=["APPROACH", "CLOSE", "HOLD", "RELEASE"], stage_reference_timing=True
        )
    return result


def encode_command(
    interface,
    cluster,
    q_seed,
    tips,
    phase,
    age_s,
    scale,
    offset,
    contact_targets=None,
    skeleton=None,
):
    """Raw API units -> network command. Same phase/age suffix in all arms."""
    if phase.shape != age_s.shape:
        raise ValueError("phase and age shapes differ")
    num_phases = 4 if interface == "staged_skeleton_contact" else 3
    if torch.any((phase < 0) | (phase >= num_phases)):
        raise ValueError("Invalid phase")
    if not torch.isfinite(age_s).all() or torch.any(age_s < 0):
        raise ValueError("Invalid phase age")
    parts = []
    if interface in ("cluster", "hybrid"):
        if cluster.shape != phase.shape or torch.any((cluster < 0) | (cluster > 5)):
            raise ValueError("Invalid cluster")
        parts.append(torch.nn.functional.one_hot(cluster.long(), 6).float())
    if interface in ("joint", "joint_contact"):
        if q_seed.shape != (*phase.shape, 22) or not torch.isfinite(q_seed).all():
            raise ValueError("Invalid joint command")
        parts.append((q_seed - offset) / scale.clamp_min(1e-6))
    if interface in ("fingertip", "fingertip_contact", "hybrid"):
        if tips.shape != (*phase.shape, 5, 3) or not torch.isfinite(tips).all():
            raise ValueError("Invalid fingertip command")
        parts.append(tips.flatten(-2) / 0.1)
    if interface in ("skeleton_contact", "staged_skeleton_contact"):
        if (
            skeleton is None
            or skeleton.shape != (*phase.shape, 20, 3)
            or not torch.isfinite(skeleton).all()
        ):
            raise ValueError("Skeleton command requires 20 palm-frame points")
        parts.append(skeleton.flatten(-2) / 0.1)
    if interface in (
        "joint_contact",
        "fingertip_contact",
        "skeleton_contact",
        "staged_skeleton_contact",
    ):
        if contact_targets is None or contact_targets.shape != (*phase.shape, 5):
            raise ValueError("Contact interface requires five explicit ternary contact targets")
        if (
            not torch.isfinite(contact_targets).all()
            or not torch.isin(contact_targets, contact_targets.new_tensor([-1, 0, 1])).all()
        ):
            raise ValueError("Contact target must be -1 unspecified, 0 forbidden, or 1 required")
        parts.append(torch.nn.functional.one_hot(contact_targets.long() + 1, 3).flatten(-2).float())
    if interface not in PAYLOAD_WIDTH:
        raise ValueError("Unknown interface")
    parts.extend(
        [
            torch.nn.functional.one_hot(phase.long(), num_phases).float(),
            age_s.clamp(max=5)[..., None] / 5,
        ]
    )
    return torch.cat(parts, -1)
