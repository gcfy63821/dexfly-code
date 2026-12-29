"""One policy with optional joint, fingertip, contact and object-motion goals."""
import torch
from torch import nn

from dexfly_interface.hand_goal_student import HandGoalStudent
from dexfly_interface.hand_fk import HandFK
from dexfly_interface.masked_goal import TIME_OFFSETS, finger_to_joint_mask, temporal_reference
from dexfly_interface.contact_goal import gather_contact_goal

PACKET_KEYS = ("joint_q", "joint_mask", "tip_pos", "tip_mask", "contact_state",
               "contact_mask", "contact_pos", "contact_pos_mask", "object_velocity",
               "object_mask", "modality_mask")


class UnifiedGoalStudent(nn.Module):
    def __init__(self, action_scale, action_offset):
        super().__init__()
        self.base = HandGoalStudent(action_scale, action_offset)
        self.joint_encoder = nn.Sequential(nn.Linear(4 * 22 * 2 + 4, 128), nn.ELU(),
                                           nn.Linear(128, 64), nn.ELU())
        self.tip_encoder = nn.Sequential(nn.Linear(15 + 5, 128), nn.ELU(),
                                         nn.Linear(128, 64), nn.ELU())
        self.contact_encoder = nn.Sequential(nn.Linear(4 * 30 + 4, 128), nn.ELU(),
                                             nn.Linear(128, 64), nn.ELU())
        self.object_encoder = nn.Sequential(nn.Linear(12, 128), nn.ELU(),
                                            nn.Linear(128, 64), nn.ELU())
        self.fusion = nn.Sequential(nn.Linear(4 * 64 + 4, 128), nn.ELU(),
                                    nn.Linear(128, 64), nn.ELU())

    def load_hand_goal(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        self.base.load_state_dict(saved["student_state_dict"])

    def forward(self, history, packet):
        n = len(history)
        shapes = dict(joint_q=(n, 4, 22), joint_mask=(n, 4, 22),
                      tip_pos=(n, 5, 3), tip_mask=(n, 5),
                      contact_state=(n, 4, 5), contact_mask=(n, 4, 5),
                      contact_pos=(n, 4, 5, 3), contact_pos_mask=(n, 4, 5),
                      object_velocity=(n, 6), object_mask=(n, 6), modality_mask=(n, 4))
        if set(packet) != set(PACKET_KEYS) or any(packet[k].shape != shape for k, shape in shapes.items()):
            raise ValueError("Unified goal packet schema differs")
        if not all(torch.isfinite(packet[k]).all() for k in PACKET_KEYS):
            raise ValueError("Nonfinite unified goal")
        m = packet["modality_mask"]
        if not ((m == 0) | (m == 1)).all() or (m.sum(-1) < 1).any():
            raise ValueError("At least one modality must be active")
        masks = [packet[key].flatten(1) for key in
                 ("joint_mask", "tip_mask", "contact_mask", "object_mask")]
        bits = torch.cat([*masks, packet["contact_pos_mask"].flatten(1)], dim=1)
        if not ((bits == 0) | (bits == 1)).all():
            raise ValueError("Goal validity masks must be binary")
        available = torch.stack([mask.any(dim=1) for mask in masks], dim=1)
        if not (available & m.bool()).any(dim=1).all():
            raise ValueError("An active modality must contain a valid target")
        base = self.base
        _, hidden = base.history(base.frame((history - base.state_mean) / base.state_scale))
        times = history.new_tensor(TIME_OFFSETS)[None].expand(n, -1)
        joint_mask = packet["joint_mask"] * m[:, 0, None, None]
        joint = ((packet["joint_q"] - base.action_offset) / base.action_scale).clamp(-2, 2) * joint_mask
        z_joint = self.joint_encoder(torch.cat((joint.flatten(1), joint_mask.flatten(1), times), -1)) * m[:, 0, None]
        tip_mask = packet["tip_mask"] * m[:, 1, None]
        tip = (packet["tip_pos"] / .1).clamp(-3, 3) * tip_mask[:, :, None]
        z_tip = self.tip_encoder(torch.cat((tip.flatten(1), tip_mask), -1)) * m[:, 1, None]
        contact_mask = packet["contact_mask"] * m[:, 2, None, None]
        contact_state = packet["contact_state"] * contact_mask
        point_mask = packet["contact_pos_mask"] * contact_mask
        point = (packet["contact_pos"] / .1).clamp(-3, 3) * point_mask[..., None]
        z_contact = self.contact_encoder(torch.cat((contact_state.flatten(1), contact_mask.flatten(1),
            point.flatten(1), point_mask.flatten(1), times), -1)) * m[:, 2, None]
        object_mask = packet["object_mask"] * m[:, 3, None]
        object_velocity = packet["object_velocity"] * object_mask
        z_object = self.object_encoder(torch.cat((object_velocity, object_mask), -1)) * m[:, 3, None]
        encoded = self.fusion(torch.cat((z_joint, z_tip, z_contact, z_object, m), -1))
        return base.head(torch.cat((hidden[-1], encoded), -1))


class UnifiedGoalAdapter:
    def __init__(self, arm, count, device, seed, goal_q):
        if arm not in ("single", "combined"):
            raise ValueError(arm)
        self.arm, self.device, self.goal_q = arm, device, goal_q
        generator = torch.Generator().manual_seed(seed)
        self.modality = torch.zeros(count, 4, device=device)
        self.finger = torch.ones(count, 5, device=device)
        self.static = torch.rand(count, generator=generator).to(device) < .25
        for i in range(count):
            if arm == "single" or torch.rand((), generator=generator).item() < .5:
                available = torch.randperm(3, generator=generator)[:1]
            else:
                k = int(torch.randint(2, 4, (), generator=generator))
                available = torch.randperm(3, generator=generator)[:k]
                self.static[i] = True
            self.modality[i, available.to(device)] = 1.
            if arm == "combined":
                k = 5 if torch.rand((), generator=generator).item() < .3 else int(torch.randint(1, 5, (), generator=generator))
                self.finger[i] = 0
                self.finger[i, torch.randperm(5, generator=generator)[:k].to(device)] = 1
        self.fk = HandFK(device=device)
        self.tips = self.fk(goal_q)

    def packet(self, command, contact_bank):
        n = len(self.goal_q)
        temporal = temporal_reference(command)
        joint = torch.where(self.static[:, None, None], self.goal_q[:, None].expand(-1, 4, -1), temporal)
        joint_mask = finger_to_joint_mask(self.finger)[:, None].expand(-1, 4, -1) * self.modality[:, 0, None, None]
        joint *= joint_mask
        tip_mask = self.finger * self.modality[:, 1, None]
        tip = self.tips * tip_mask[:, :, None]
        state, contact_mask, position, point_mask = gather_contact_goal(contact_bank, command,
            "temporal_contact", self.finger)
        terminal = torch.as_tensor(contact_bank["lengths"], device=self.device).long() - 1
        episode = torch.arange(n, device=self.device)
        end_state = contact_bank["state"][episode, terminal].float()
        end_pos = contact_bank["pos"][episode, terminal]
        end_mask = contact_bank["pos_mask"][episode, terminal].float()
        state = torch.where(self.static[:, None, None], end_state[:, None], state)
        position = torch.where(self.static[:, None, None, None], end_pos[:, None], position)
        point_mask = torch.where(self.static[:, None, None], end_mask[:, None], point_mask)
        contact_mask = self.finger[:, None].expand(-1, 4, -1) * self.modality[:, 2, None, None]
        state *= contact_mask
        point_mask *= contact_mask * state
        position *= point_mask[..., None]
        return dict(joint_q=joint, joint_mask=joint_mask, tip_pos=tip, tip_mask=tip_mask,
                    contact_state=state, contact_mask=contact_mask,
                    contact_pos=position, contact_pos_mask=point_mask,
                    object_velocity=torch.zeros(n, 6, device=self.device),
                    object_mask=torch.zeros(n, 6, device=self.device),
                    modality_mask=self.modality)
