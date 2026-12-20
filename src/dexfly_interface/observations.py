"""Sensor measurements → the released students' 107D local hand frame."""
import numpy as np
import torch

from .hoi.benchmark.tactile_observation import tactile_proprio_frame
from .hoi.interaction.grasp_student import grasp_observation, wrist_frame_from_palm_poses


def local_frame_from_measurements(*, q, dq, previous_action_normalized,
                                  palm_pose_wxyz, previous_palm_pose_wxyz,
                                  fingertip_force_world_n, sensor_quat_world_wxyz,
                                  fingertip_valid, dt_s=1 / 30):
    """Return one H-frame in training order; no object pose is consumed.

    Finger order is thumb, index, middle, ring, pinky. ``previous_action`` is
    the normalized applied finger target from the preceding control step.
    Force features use the original 10 N scale and 40 N clipping.
    """
    def array(value, shape):
        x = np.asarray(value, dtype=np.float32)
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError(f"Expected finite {shape} measurement")
        return x
    q = array(q, (22,))
    dq = array(dq, (22,))
    action = array(previous_action_normalized, (22,))
    palm = array(palm_pose_wxyz, (7,))
    previous = None if previous_palm_pose_wxyz is None else array(previous_palm_pose_wxyz, (7,))
    force = array(fingertip_force_world_n, (5, 3))
    sensor = array(sensor_quat_world_wxyz, (5, 4))
    valid = np.asarray(fingertip_valid)
    if valid.shape != (5,) or not np.isin(valid, (0, 1)).all():
        raise ValueError("Expected five binary fingertip validity bits")
    wrist = wrist_frame_from_palm_poses(palm, previous, dt_s)
    t = lambda x: torch.as_tensor(x[None], dtype=torch.float32)
    frame = tactile_proprio_frame(t(q), t(dq), t(action), t(wrist),
                                  t(force), t(sensor), t(valid.astype(np.float32)),
                                  palm_quat_wxyz=t(palm[3:]))
    return grasp_observation(frame, 107)[0].numpy()
