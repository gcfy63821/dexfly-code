"""Load released students without Isaac Lab or the training repository."""
from collections import deque
from pathlib import Path

import numpy as np
import torch
from dexfly_interface.checkpoint_io import prompt_name

from .history_models import HistoryTransformer
from .interface_student import InterfaceStudent
from .masked_goal import IndependentGoalStudent
from .unified_goal import UnifiedGoalStudent


def unified_joint_packet(goal_q, finger_mask):
    """One valid joint prompt for the combined student; zero-valued joints remain valid."""
    from .masked_goal import finger_to_joint_mask
    q = torch.as_tensor(np.asarray(goal_q, dtype=np.float32)).reshape(1, 22)
    fingers = torch.as_tensor(np.asarray(finger_mask, dtype=np.float32)).reshape(1, 5)
    if not torch.isfinite(q).all() or not torch.isin(fingers, torch.tensor([0., 1.])).all() or fingers.sum() < 1:
        raise ValueError("Expected finite q and a nonempty binary finger mask")
    joint_mask = finger_to_joint_mask(fingers)[:, None].expand(-1, 4, -1).clone()
    return dict(
        joint_q=q[:, None].expand(-1, 4, -1).clone(), joint_mask=joint_mask,
        tip_pos=torch.zeros(1, 5, 3), tip_mask=torch.zeros(1, 5),
        contact_state=torch.zeros(1, 4, 5), contact_mask=torch.zeros(1, 4, 5),
        contact_pos=torch.zeros(1, 4, 5, 3), contact_pos_mask=torch.zeros(1, 4, 5),
        object_velocity=torch.zeros(1, 6), object_mask=torch.zeros(1, 6),
        modality_mask=torch.tensor([[1., 0., 0., 0.]]),
    )


class StudentRuntime:
    """One causal policy instance. Reset before each independent grasp trial.

    ``frame`` is the calibrated local observation from the simulation adapter.
    For joint_prompt it has 107 channels and ``goal_q`` supplies the final 22.
    For masked students it has 107 channels; masks distinguish missing targets
    from valid targets whose numeric value is zero.
    """

    def __init__(self, checkpoint: str | Path, device="cpu"):
        self.device = torch.device(device)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.metadata = saved["metadata"]
        state = saved["student_state_dict"]
        self.arm = prompt_name(self.metadata.get("arm"))
        if self.arm == "combined":
            self.model = UnifiedGoalStudent(state["base.action_scale"], state["base.action_offset"])
            self.frame_width = 107
        elif self.arm in ("joint", "fingertip"):
            self.model = IndependentGoalStudent(
                state["base.action_scale"], state["base.action_offset"], self.arm
            )
            self.frame_width = 107
        elif self.metadata.get("interface") == "contact_establishment_q":
            if self.metadata.get("architecture") == "transformer":
                self.model = HistoryTransformer(history_length=8)
            elif self.metadata.get("architecture"):
                raise ValueError(f"Unsupported architecture: {self.metadata['architecture']}")
            else:
                self.model = InterfaceStudent("contact_establishment_q", history_length=8)
            self.frame_width = 129
        else:
            raise ValueError("Unsupported checkpoint interface")
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.scale = torch.as_tensor(
            saved.get("action_scale", state.get("base.action_scale")), device=self.device
        )
        self.offset = torch.as_tensor(
            saved.get("action_offset", state.get("base.action_offset")), device=self.device
        )
        self.frames = deque(maxlen=8)

    def reset(self):
        self.frames.clear()

    @torch.no_grad()
    def infer_history(self, history, *, goal_q):
        """Return a normalized action for a host-owned H8x107 control loop.

        Unlike ``step``, this method keeps no per-trial history. It is intended
        for hosts that already collect and reset histories per environment.
        """
        if self.frame_width != 129:
            raise ValueError("This host adapter supports joint-prompt checkpoints")
        h = np.asarray(history, dtype=np.float32)
        q = np.asarray(goal_q, dtype=np.float32)
        if h.shape != (8, 107) or q.shape != (22,) or not np.isfinite(h).all() or not np.isfinite(q).all():
            raise ValueError("Expected finite H8x107 feedback and 22D joint goal")
        encoded_q = (q - self.offset.cpu().numpy()) / self.scale.cpu().numpy()
        full = np.concatenate((h, np.broadcast_to(encoded_q, (8, 22))), axis=1)
        action = self.model(torch.as_tensor(full[None], device=self.device))[0]
        return action.clamp(-1, 1).cpu().numpy()

    @torch.no_grad()
    def step(self, frame, *, goal_q=None, finger_mask=None, packet=None):
        x = np.asarray(frame, dtype=np.float32)
        if x.shape != (107,) or not np.isfinite(x).all():
            raise ValueError("Expected finite calibrated 107D local frame")
        if self.frame_width == 129:
            q = np.asarray(goal_q, dtype=np.float32)
            if q.shape != (22,) or not np.isfinite(q).all():
                raise ValueError("Joint prompt needs finite 22D desired q")
            encoded_q = (q - self.offset.cpu().numpy()) / self.scale.cpu().numpy()
            x = np.concatenate((x, encoded_q))
        frames = [*self.frames, x][-8:]
        h = np.stack([frames[0]] * (8 - len(frames)) + frames)
        history = torch.as_tensor(h[None], device=self.device)
        if self.arm == "combined":
            if packet is None:
                raise ValueError("The combined student requires an explicit packet and active modality mask")
            packet = {k: torch.as_tensor(v, dtype=torch.float32, device=self.device)
                      for k, v in packet.items()}
            action = self.model(history, packet)
        elif self.arm in ("joint", "fingertip"):
            q = torch.as_tensor(np.asarray(goal_q, dtype=np.float32)[None], device=self.device)
            fm = torch.as_tensor(np.asarray(finger_mask, dtype=np.float32)[None], device=self.device)
            action = self.model(history, q, fm)
        else:
            action = self.model(history)
        target = (action[0].clamp(-1, 1) * self.scale + self.offset).cpu().numpy()
        if not np.isfinite(target).all():
            raise ValueError("Nonfinite student target")
        self.frames.append(x.copy())
        return target
