from pathlib import Path

import numpy as np
import torch

from dexfly_interface.button_grasp import ButtonGraspInterface
from dexfly_interface.inference import StudentRuntime, unified_joint_packet
from dexfly_interface.observations import local_frame_from_measurements


ROOT = Path(__file__).resolve().parents[1]


def test_released_students_load_and_act():
    paths = [
        "joint_prompt/seed42", "joint_prompt/seed43",
        "mask_joint/round20", "mask_tip/round20", "mask_mixed/round20",
        "paired/right_seed42", "paired/left_seed42",
        "paired/right_seed43", "paired/left_seed43",
    ]
    for name in paths:
        runtime = StudentRuntime(ROOT / "checkpoints" / name / "student.pt")
        packet = unified_joint_packet(np.zeros(22), np.ones(5)) if runtime.arm == "u1_mixed" else None
        action = runtime.step(np.zeros(107), goal_q=np.zeros(22), finger_mask=np.ones(5), packet=packet)
        assert action.shape == (22,) and np.isfinite(action).all(), name


def test_unified_inactive_values_do_not_change_action():
    runtime = StudentRuntime(ROOT / "checkpoints/mask_mixed/round20/student.pt")
    packet = unified_joint_packet(np.zeros(22), [1, 0, 0, 0, 0])
    history = torch.zeros(1, 8, 107)
    with torch.no_grad():
        reference = runtime.model(history, packet)
        modified = {key: value.clone() for key, value in packet.items()}
        modified["joint_q"][:, :, 5:] = 10.0
        modified["tip_pos"][:] = 50.0
        output = runtime.model(history, modified)
    torch.testing.assert_close(reference, output, atol=0, rtol=0)


def test_button_release_and_sensor_frame():
    frame = local_frame_from_measurements(
        q=np.zeros(22), dq=np.zeros(22), previous_action_normalized=np.zeros(22),
        palm_pose_wxyz=np.array([0, 0, 0, 1, 0, 0, 0]), previous_palm_pose_wxyz=None,
        fingertip_force_world_n=np.zeros((5, 3)),
        sensor_quat_world_wxyz=np.tile([1, 0, 0, 0], (5, 1)),
        fingertip_valid=np.ones(5),
    )
    assert frame.shape == (107,)
    controller = ButtonGraspInterface(ROOT / "checkpoints/joint_prompt/seed42/student.pt",
                                      np.ones(22), np.zeros(22))
    np.testing.assert_array_equal(controller.step(frame, False), np.ones(22))
    first = controller.step(frame, True)
    np.testing.assert_array_equal(controller.step(frame, False), np.ones(22))
    second = controller.step(frame, True)
    np.testing.assert_allclose(first, second, atol=0, rtol=0)


def test_joint_prompt_uses_training_normalization():
    runtime = StudentRuntime(ROOT / "checkpoints/joint_prompt/seed42/student.pt")
    q = runtime.offset.cpu().numpy() + .37 * runtime.scale.cpu().numpy()
    result = runtime.step(np.zeros(107), goal_q=q)
    np.testing.assert_allclose(runtime.frames[-1][107:], .37, atol=2e-7)
    history = torch.as_tensor(np.repeat(runtime.frames[-1][None, None], 8, axis=1))
    with torch.no_grad():
        expected = (runtime.model(history)[0].clamp(-1, 1) * runtime.scale + runtime.offset).numpy()
    np.testing.assert_allclose(result, expected, atol=0)
