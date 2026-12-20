"""Low-frequency grasp commands and a proprioceptive/tactile execution student."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

PHASES = ("FORM", "HOLD", "RELEASE")
GRASP_TYPES = ("power", "pinch", "tripod", "custom") + tuple(f"cluster_{i}" for i in range(6))
PRIMITIVE_TYPES = ("box", "cylinder", "sphere", "other")


def primitive_context(primitive):
    """10D object-local primitive: type one-hot, center xyz, full xyz size in metres.

    The same representation accepts a simulator-derived or perception-derived
    approximation; no source identity enters the policy.
    """
    if primitive["kind"] not in PRIMITIVE_TYPES:
        raise ValueError("Unknown primitive type")
    center = np.asarray(primitive["center_xyz_m"], dtype=np.float32)
    size = np.asarray(primitive["size_xyz_m"], dtype=np.float32)
    if (
        center.shape != (3,)
        or size.shape != (3,)
        or not np.isfinite(center).all()
        or not np.isfinite(size).all()
        or np.any(size <= 0)
    ):
        raise ValueError("Primitive center and positive size must be finite xyz metres")
    kind = np.zeros(4, dtype=np.float32)
    kind[PRIMITIVE_TYPES.index(primitive["kind"])] = 1.0
    return np.concatenate((kind, center, size))


def primitive_from_bounds(kind, bounds_min, bounds_max):
    """Convert an object-local AABB to the student primitive approximation."""
    low = np.asarray(bounds_min, dtype=np.float32)
    high = np.asarray(bounds_max, dtype=np.float32)
    primitive = {
        "kind": kind,
        "center_xyz_m": ((low + high) / 2).tolist(),
        "size_xyz_m": (high - low).tolist(),
    }
    primitive_context(primitive)
    return primitive


def grasp_observation(frame, state_dim=107):
    """Adapt raw113: intrinsic XYZ wrist coordinates to local physical twist.

    Absolute wrist pose is used only for this coordinate transform, never emitted.
    The wrist/palm origin coincides with the floating URDF rotation-chain origin.
    """
    if frame.shape[-1] == 113 and state_dim in (101, 107):
        cat = (
            (lambda xs: torch.cat(xs, -1))
            if torch.is_tensor(frame)
            else (lambda xs: np.concatenate(xs, axis=-1))
        )
        if state_dim == 101:
            return cat((frame[..., :66], frame[..., 78:]))
        sin, cos = (torch.sin, torch.cos) if torch.is_tensor(frame) else (np.sin, np.cos)
        a, b, c = (frame[..., i : i + 1] for i in (69, 70, 71))
        dx, dy, dz = (frame[..., i : i + 1] for i in (72, 73, 74))
        da, db, dc = (frame[..., i : i + 1] for i in (75, 76, 77))
        # R = Rx(a) Ry(b) Rz(c); apply R transpose to world linear velocity.
        x = dx
        y = cos(a) * dy + sin(a) * dz
        z = -sin(a) * dy + cos(a) * dz
        u = cos(b) * x - sin(b) * z
        w = sin(b) * x + cos(b) * z
        linear = cat((cos(c) * u + sin(c) * y, -sin(c) * u + cos(c) * y, w))
        # Body angular velocity from the intrinsic XYZ joint-rate Jacobian.
        angular = cat(
            (
                cos(c) * cos(b) * da + sin(c) * db,
                -sin(c) * cos(b) * da + cos(c) * db,
                sin(b) * da + dc,
            )
        )
        return cat((frame[..., :66], linear, angular, frame[..., 78:]))
    if frame.shape[-1] != state_dim:
        raise ValueError(f"Expected {state_dim}-channel grasp observation")
    return frame


def perturb_grasp_history(history):
    """Perturb deployable H8x107 measurements without touching teacher state."""
    if history.shape[-1] != 107:
        raise ValueError("Sensor augmentation expects the 107D local hand frame")
    result = history.clone()
    result[..., 0:22] += torch.randn_like(result[..., 0:22]) * 0.01
    result[..., 22:44] += torch.randn_like(result[..., 22:44]) * 0.02
    result[..., 66:72] += torch.randn_like(result[..., 66:72]) * 0.01
    shape = (*result.shape[:-1], 5, 1)
    gain = 1.0 + torch.randn(shape, device=result.device, dtype=result.dtype) * 0.1
    drop = torch.rand((*result.shape[:-1], 5), device=result.device) < 0.02
    for start in (72, 87):
        value = result[..., start : start + 15].reshape(*result.shape[:-1], 5, 3) * gain
        result[..., start : start + 15] = torch.where(drop[..., None], 0.0, value).reshape(
            *result.shape[:-1], 15
        )
    result[..., 102:107] = torch.where(drop, 0.0, result[..., 102:107])
    return result


def wrist_frame_from_palm_poses(palm_pose, previous_palm_pose=None, dt_s=1 / 30):
    """Raw 12D wrist frame matching the floating-hand intrinsic XYZ joints.

    The returned absolute position/orientation is only an intermediate for
    ``grasp_observation(..., 107)``, which emits the local 6D twist instead.
    """
    from scipy.spatial.transform import Rotation

    current = np.asarray(palm_pose, dtype=np.float64)
    if current.shape != (7,) or not np.isfinite(current).all() or not dt_s > 0:
        raise ValueError("Expected finite palm xyz+wxyz and positive dt_s")
    current_angles = Rotation.from_quat(current[[4, 5, 6, 3]]).as_euler("XYZ")
    frame = np.zeros(12, dtype=np.float32)
    frame[:3] = current[:3]
    frame[3:6] = current_angles
    if previous_palm_pose is not None:
        previous = np.asarray(previous_palm_pose, dtype=np.float64)
        if previous.shape != (7,) or not np.isfinite(previous).all():
            raise ValueError("Expected finite previous palm xyz+wxyz")
        previous_angles = Rotation.from_quat(previous[[4, 5, 6, 3]]).as_euler("XYZ")
        frame[6:9] = (current[:3] - previous[:3]) / dt_s
        frame[9:12] = ((current_angles - previous_angles + np.pi) % (2 * np.pi) - np.pi) / dt_s
    return frame


def object_context_from_poses(palm_pose, object_pose):
    """Object center and orientation in the measured palm frame (9 channels).

    Poses are [..., xyz, quaternion wxyz]. The orientation uses the first two
    columns of the relative rotation matrix, so the representation is smooth
    across the quaternion sign change.
    """
    palm = np.asarray(palm_pose, dtype=np.float32)
    obj = np.asarray(object_pose, dtype=np.float32)
    if palm.shape != obj.shape or palm.shape[-1] != 7:
        raise ValueError("Expected matching [...,7] poses")

    def matrix(q):
        q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
        w, x, y, z = np.moveaxis(q, -1, 0)
        return np.stack(
            (
                1 - 2 * (y * y + z * z),
                2 * (x * y - z * w),
                2 * (x * z + y * w),
                2 * (x * y + z * w),
                1 - 2 * (x * x + z * z),
                2 * (y * z - x * w),
                2 * (x * z - y * w),
                2 * (y * z + x * w),
                1 - 2 * (x * x + y * y),
            ),
            axis=-1,
        ).reshape(*q.shape[:-1], 3, 3)

    palm_rot = matrix(palm[..., 3:])
    object_rot = matrix(obj[..., 3:])
    relative_rot = np.swapaxes(palm_rot, -2, -1) @ object_rot
    relative_pos = (np.swapaxes(palm_rot, -2, -1) @ (obj[..., :3] - palm[..., :3])[..., None])[
        ..., 0
    ]
    return np.concatenate(
        (
            relative_pos,
            relative_rot[..., :, :2].swapaxes(-2, -1).reshape(*relative_pos.shape[:-1], 6),
        ),
        axis=-1,
    )


def object_context_with_status(palm_pose, object_pose, valid, age_s):
    """Relative object pose followed by measurement validity and age (11D).

    ``valid`` describes the reliability of the latest object measurement, not
    whether the agent command constrains object motion. A held estimate can be
    passed with valid=False and its actual age in seconds.
    """
    pose = object_context_from_poses(palm_pose, object_pose)
    valid = np.asarray(valid, dtype=np.float32)
    age = np.asarray(age_s, dtype=np.float32)
    shape = pose.shape[:-1]
    if valid.shape != shape or age.shape != shape or not np.isfinite(age).all() or np.any(age < 0):
        raise ValueError("Object validity and nonnegative age must match pose batch shape")
    if not np.isin(valid, [0.0, 1.0]).all():
        raise ValueError("Object validity must be binary")
    return np.concatenate((pose, valid[..., None], age[..., None]), axis=-1)


@dataclass
class GraspCommand:
    q_seed: object | None = None
    phase: str = "FORM"
    grasp_type: str = "custom"
    seed_adherence: float | None = None
    tip_target_palm_m: object | None = None

    def tensors(self, device="cpu"):
        q = torch.as_tensor(
            np.zeros(22, dtype=np.float32) if self.q_seed is None else self.q_seed,
            dtype=torch.float32,
            device=device,
        )
        if q.shape != (22,) or not torch.isfinite(q).all():
            raise ValueError("q_seed needs 22 finite radians")
        if self.phase not in PHASES or self.grasp_type not in GRASP_TYPES:
            raise ValueError("Unknown grasp phase/type")
        if self.seed_adherence is not None and (
            not np.isfinite(self.seed_adherence) or not 0 <= self.seed_adherence <= 1
        ):
            raise ValueError("seed_adherence must be in [0,1]")
        if self.tip_target_palm_m is not None:
            tips = torch.as_tensor(self.tip_target_palm_m, dtype=torch.float32, device=device)
            if tips.shape != (5, 3) or not torch.isfinite(tips).all():
                raise ValueError("Palm-frame fingertip target needs five finite xyz points")
        return q, PHASES.index(self.phase), GRASP_TYPES.index(self.grasp_type)


class GraspStudent(nn.Module):
    def __init__(
        self,
        scale,
        offset,
        state_dim=113,
        num_grasp_types=4,
        command_mode="both",
        object_dim=0,
        seed_anchor=0.0,
        form_ramp=False,
        geometry_dim=0,
        tip_dim=0,
        goal_dim=0,
    ):
        super().__init__()
        if state_dim not in (101, 107, 113):
            raise ValueError("Unsupported grasp observation width")
        self.state_dim = state_dim
        self.num_grasp_types = num_grasp_types
        if command_mode not in ("both", "cluster_only", "seed_only", "tip_only"):
            raise ValueError("Unknown command mode")
        self.command_mode = command_mode
        if object_dim not in (0, 9, 11):
            raise ValueError("Unsupported object observation width")
        self.object_dim = object_dim
        if geometry_dim not in (0, 10):
            raise ValueError("Unsupported primitive geometry width")
        self.geometry_dim = geometry_dim
        if tip_dim not in (0, 15):
            raise ValueError("Fingertip command width must be 0 or 15")
        if goal_dim not in (0, 9):
            raise ValueError("Object goal width must be 0 or 9")
        if command_mode == "tip_only" and tip_dim != 15:
            raise ValueError("tip_only requires five palm-frame fingertip targets")
        self.tip_dim = tip_dim
        self.goal_dim = goal_dim
        if not 0.0 <= seed_anchor <= 1.0:
            raise ValueError("seed_anchor must be in [0,1]")
        if command_mode == "tip_only" and seed_anchor:
            raise ValueError("tip_only cannot anchor to q_seed")
        self.seed_anchor = seed_anchor
        self.form_ramp = bool(form_ramp)
        self.register_buffer("action_scale", torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer("action_offset", torch.as_tensor(offset, dtype=torch.float32))
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_scale", torch.ones(state_dim))
        self.frame = nn.Sequential(nn.Linear(state_dim, 128), nn.ELU())
        self.history = nn.GRU(128, 128, batch_first=True)
        self.command = nn.Sequential(nn.Linear(25 + num_grasp_types + tip_dim, 64), nn.ELU())
        if object_dim:
            self.register_buffer("object_mean", torch.zeros(object_dim))
            self.register_buffer("object_scale", torch.ones(object_dim))
            self.object_encoder = nn.Sequential(nn.Linear(object_dim, 32), nn.ELU())
        if geometry_dim:
            self.register_buffer("geometry_mean", torch.zeros(geometry_dim))
            self.register_buffer("geometry_scale", torch.ones(geometry_dim))
            self.geometry_encoder = nn.Sequential(nn.Linear(geometry_dim, 32), nn.ELU())
        if goal_dim:
            self.register_buffer("goal_mean", torch.zeros(goal_dim))
            self.register_buffer("goal_scale", torch.ones(goal_dim))
            self.goal_encoder = nn.Sequential(nn.Linear(goal_dim, 32), nn.ELU())
        self.head = nn.Sequential(
            nn.Linear(
                192
                + (32 if object_dim else 0)
                + (32 if geometry_dim else 0)
                + (32 if goal_dim else 0),
                128,
            ),
            nn.ELU(),
            nn.Linear(128, 22),
            nn.Tanh(),
        )

    def forward_with_features(
        self,
        history,
        q_seed,
        phase,
        grasp_type,
        object_context=None,
        form_progress=None,
        seed_anchor_override=None,
        geometry_context=None,
        tip_target_palm_m=None,
        goal_context=None,
    ):
        if history.shape[1:] != (8, self.state_dim):
            raise ValueError(f"Expected H8 x {self.state_dim} proprio/tactile history")
        features = (history - self.state_mean) / self.state_scale
        _, hidden = self.history(self.frame(features))
        seed = (q_seed - self.action_offset) / self.action_scale
        kind = torch.nn.functional.one_hot(grasp_type, self.num_grasp_types)
        if self.command_mode == "cluster_only":
            seed = torch.zeros_like(seed)
        if self.command_mode in ("seed_only", "tip_only"):
            kind = torch.zeros_like(kind)
        if self.command_mode == "tip_only":
            seed = torch.zeros_like(seed)
        command_parts = [seed, torch.nn.functional.one_hot(phase, 3), kind]
        if self.tip_dim:
            if tip_target_palm_m is None or tip_target_palm_m.shape != (len(history), 5, 3):
                raise ValueError("Expected fingertip target [batch,5,3] in palm frame")
            command_parts.append(tip_target_palm_m.flatten(1) / 0.1)
        command = torch.cat(command_parts, -1).float()
        inputs = [hidden[-1], self.command(command)]
        if self.object_dim:
            if object_context is None or object_context.shape != (len(history), self.object_dim):
                raise ValueError(f"Expected object context [batch,{self.object_dim}]")
            inputs.append(
                self.object_encoder((object_context - self.object_mean) / self.object_scale)
            )
        if self.geometry_dim:
            if geometry_context is None or geometry_context.shape != (
                len(history),
                self.geometry_dim,
            ):
                raise ValueError(f"Expected geometry context [batch,{self.geometry_dim}]")
            inputs.append(
                self.geometry_encoder((geometry_context - self.geometry_mean) / self.geometry_scale)
            )
        if self.goal_dim:
            if goal_context is None or goal_context.shape != (len(history), self.goal_dim):
                raise ValueError(f"Expected object goal context [batch,{self.goal_dim}]")
            inputs.append(self.goal_encoder((goal_context - self.goal_mean) / self.goal_scale))
        policy_features = self.head[1](self.head[0](torch.cat(inputs, -1)))
        action = torch.tanh(self.head[2](policy_features))
        if self.seed_anchor or seed_anchor_override is not None:
            if seed_anchor_override is None:
                strength = torch.full(
                    (len(history),), self.seed_anchor, device=action.device, dtype=action.dtype
                )
            else:
                if seed_anchor_override.shape != (len(history),):
                    raise ValueError("Expected seed adherence [batch]")
                strength = seed_anchor_override.clamp(0, 1)
            anchor = torch.where(
                (phase != 2)[:, None], strength[:, None].expand_as(action), torch.zeros_like(action)
            )
            if self.form_ramp:
                if form_progress is None or form_progress.shape != (len(history),):
                    raise ValueError("Expected FORM progress [batch] for ramped seed anchor")
                progress = torch.where(
                    phase == 0, form_progress.clamp(0, 1), torch.ones_like(form_progress)
                )
                anchor = anchor * progress[:, None]
            action = anchor * seed.clamp(-1, 1) + (1 - anchor) * action
        return action, policy_features

    def forward(
        self,
        history,
        q_seed,
        phase,
        grasp_type,
        object_context=None,
        form_progress=None,
        seed_anchor_override=None,
        geometry_context=None,
        tip_target_palm_m=None,
        goal_context=None,
    ):
        action, _ = self.forward_with_features(
            history,
            q_seed,
            phase,
            grasp_type,
            object_context,
            form_progress,
            seed_anchor_override,
            geometry_context,
            tip_target_palm_m,
            goal_context,
        )
        return action

    @torch.no_grad()
    def fit_statistics(self, history):
        if history.shape[-1] != self.state_dim:
            raise ValueError("Statistics observation width differs")
        rows = history.reshape(-1, self.state_dim)
        mean = rows.mean(0)
        scale = rows.std(0, unbiased=False).clamp_min(0.01)
        mean[-5:] = 0
        scale[-5:] = 1
        self.state_mean.copy_(mean)
        self.state_scale.copy_(scale)

    @torch.no_grad()
    def fit_object_statistics(self, context):
        if not self.object_dim or context.shape[-1] != self.object_dim:
            raise ValueError("Object context width differs")
        self.object_mean.copy_(context.mean(0))
        self.object_scale.copy_(context.std(0, unbiased=False).clamp_min(0.02))
        if self.object_dim == 11:
            self.object_mean[-2:] = 0
            self.object_scale[-2:] = 1

    @torch.no_grad()
    def fit_geometry_statistics(self, context):
        if not self.geometry_dim or context.shape[-1] != self.geometry_dim:
            raise ValueError("Geometry context width differs")
        self.geometry_mean.copy_(context.mean(0))
        self.geometry_scale.copy_(context.std(0, unbiased=False).clamp_min(0.02))

    @torch.no_grad()
    def fit_goal_statistics(self, context):
        if not self.goal_dim or context.shape[-1] != self.goal_dim:
            raise ValueError("Goal width differs")
        self.goal_mean.copy_(context.mean(0))
        self.goal_scale.copy_(context.std(0, unbiased=False).clamp_min(0.02))


class GraspRuntime:
    """Returns absolute radian position targets, with the teacher's EMA applied once."""

    def __init__(self, path, device="cpu"):
        saved = torch.load(path, map_location=device, weights_only=False)
        state_dim = saved["student_state_dict"]["state_mean"].numel()
        object_dim = saved["student_state_dict"].get("object_mean", torch.empty(0)).numel()
        geometry_dim = saved["student_state_dict"].get("geometry_mean", torch.empty(0)).numel()
        tip_dim = saved["metadata"].get("tip_dim", 0)
        goal_dim = saved["student_state_dict"].get("goal_mean", torch.empty(0)).numel()
        self.model = GraspStudent(
            saved["action_scale"],
            saved["action_offset"],
            state_dim=state_dim,
            num_grasp_types=saved["student_state_dict"]["command.0.weight"].shape[1] - 25 - tip_dim,
            command_mode=saved["metadata"].get("command_mode", "both"),
            object_dim=object_dim,
            seed_anchor=saved["metadata"].get("seed_anchor", 0.0),
            form_ramp=bool(saved["metadata"].get("form_ramp_steps", 0)),
            geometry_dim=geometry_dim,
            tip_dim=tip_dim,
            goal_dim=goal_dim,
        ).to(device)
        self.model.load_state_dict(saved["student_state_dict"])
        self.model.eval()
        self.contact_head = None
        if saved.get("contact_head_state_dict") is not None:
            self.contact_head = nn.Linear(128, 5).to(device)
            self.contact_head.load_state_dict(saved["contact_head_state_dict"])
            self.contact_head.eval()
        self.metadata = saved["metadata"]
        self.device = device
        self.alpha = self.metadata["action_smoothing_alpha"]
        self.reset()

    def reset(self):
        self.rows = []
        self.previous_action = np.zeros(22, np.float32)
        self.previous_target = None
        self.form_ticks = 0
        self.last_phase = None
        self.last_contact_probability = None

    @torch.no_grad()
    def step_frame(
        self, frame, command, object_context=None, geometry_context=None, goal_context=None
    ):
        q, phase, kind = command.tensors(self.device)
        if phase == 0:
            if self.last_phase != 0:
                self.form_ticks = 0
            self.form_ticks += 1
        self.last_phase = phase
        if command.grasp_type not in self.metadata["supported_grasp_types"]:
            raise ValueError("Grasp type has not been trained")
        frame = grasp_observation(np.asarray(frame, dtype=np.float32), self.model.state_dim).copy()
        if frame.shape != (self.model.state_dim,) or not np.isfinite(frame).all():
            raise ValueError("Expected finite measured grasp state")
        frame[44:66] = self.previous_action
        self.rows.append(frame)
        self.rows = self.rows[-8:]
        history = np.asarray([self.rows[0]] * (8 - len(self.rows)) + self.rows)
        context = (
            None
            if object_context is None
            else torch.as_tensor(object_context, dtype=torch.float32, device=self.device)[None]
        )
        geometry = (
            None
            if geometry_context is None
            else torch.as_tensor(geometry_context, dtype=torch.float32, device=self.device)[None]
        )
        tips = (
            None
            if command.tip_target_palm_m is None
            else torch.as_tensor(
                command.tip_target_palm_m, dtype=torch.float32, device=self.device
            )[None]
        )
        goal = (
            None
            if goal_context is None
            else torch.as_tensor(goal_context, dtype=torch.float32, device=self.device)[None]
        )
        ramp_steps = self.metadata.get("form_ramp_steps", 0)
        progress = (
            torch.tensor([min(self.form_ticks / max(ramp_steps, 1), 1.0)], device=self.device)
            if ramp_steps
            else None
        )
        override = (
            torch.tensor([command.seed_adherence], device=self.device, dtype=torch.float32)
            if command.seed_adherence is not None
            else None
        )
        raw, features = self.model.forward_with_features(
            torch.as_tensor(history, device=self.device)[None],
            q[None],
            torch.tensor([phase], device=self.device),
            torch.tensor([kind], device=self.device),
            context,
            progress,
            override,
            geometry,
            tips,
            goal,
        )
        raw = raw[0]
        if self.contact_head is not None:
            self.last_contact_probability = self.contact_head(features).sigmoid()[0].cpu().numpy()
        nominal = (self.model.action_offset + self.model.action_scale * raw).cpu().numpy()
        previous = frame[:22] if self.previous_target is None else self.previous_target
        target = self.alpha * nominal + (1 - self.alpha) * previous
        if target.shape != (22,) or not np.isfinite(target).all():
            raise ValueError("Nonfinite or malformed finger joint target")
        self.previous_action = raw.cpu().numpy()
        self.previous_target = target.copy()
        return target

    def get_status(self):
        probabilities = self.last_contact_probability
        return {
            "phase": None if self.last_phase is None else PHASES[self.last_phase],
            "contact_probability": None if probabilities is None else probabilities.copy(),
            "contact_estimate": None if probabilities is None else (probabilities >= 0.5),
            "contact_source": "student_auxiliary_head" if probabilities is not None else None,
        }
