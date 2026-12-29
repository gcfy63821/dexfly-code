from pathlib import Path

import numpy as np
import pytest

from dexfly_interface.agent_harness import PoseBank
from dexfly_interface.deployment import GraspDeployment
from dexfly_interface.sharpa import REAL_LIMITS, HandSample

ROOT = Path(__file__).resolve().parents[1]


def test_measured_handoff_and_hold():
    policy = GraspDeployment(ROOT / "checkpoints/joint_prompt/seed42/student.pt")
    pose = PoseBank(joint_names=policy.joint_names).preview(1)
    pre = np.array(pose.pregrasp_q_rad, dtype=np.float32)
    force = np.arange(15).reshape(5, 3)

    def sample(i):
        t = i / 30
        return HandSample(pre, np.full(22, i), np.zeros(6), force, t, np.full(5, t), t)

    args = {"goal_q": pose.prompt["q"], "pregrasp_q": pre, "now_s": 8 / 30}
    h = [(sample(i), i / 30) for i in range(8)]
    with pytest.raises(ValueError):
        policy.start(history=h[1:], **args)
    policy.start(history=h, **args)
    previous = policy.previous_target.copy()
    first = policy.step(sample(8), now_s=8 / 30)
    np.testing.assert_array_equal([f[22] for f in policy.history], np.arange(1, 9))
    np.testing.assert_allclose(policy.history[-1][72:87], force[::-1].flatten() / 10)
    raw = policy.previous_action.copy()
    expected = 0.4 * (policy.offset + policy.scale * raw) + 0.6 * previous
    np.testing.assert_allclose(first, expected.clip(*REAL_LIMITS.T))
    for i in range(9, 38):
        target = policy.step(sample(i), now_s=i / 30)
        if i == 9:
            np.testing.assert_array_equal(policy.history[-1][44:66], raw)
    assert policy.mode == "hold" and policy.ticks == 30
    np.testing.assert_array_equal(policy.step(sample(38), now_s=38 / 30), target)
    with pytest.raises(ValueError):
        policy.step(sample(39), now_s=3.0)
    policy.reset()
    with pytest.raises(RuntimeError):
        policy.step(sample(40), now_s=40 / 30)


def test_agent_measured_mode_matches_direct_control():
    from interface.agent_tools.harness import AgentToolHarness

    ckpt = ROOT / "checkpoints/joint_prompt/seed42/student.pt"
    host = AgentToolHarness(ckpt, real_hand=True)
    policy = GraspDeployment(ckpt)
    selected = host.call("dexfly_select_grasp", grasp_id=1, pregrasp_closure_percent=30)
    pre = np.asarray(selected["pregrasp_q_rad"])

    def sample(i):
        t = i / 30
        return HandSample(
            pre, np.zeros(22), np.zeros(6), np.zeros((5, 3)), t, np.full(5, t), t
        )

    history = [(sample(i), i / 30) for i in range(8)]
    for s, t in history:
        host.observe_pregrasp(s, t)
    host.call("dexfly_activate")
    policy.start(
        goal_q=selected["prompt"]["q"], pregrasp_q=pre, history=history, now_s=8 / 30
    )
    for i in range(8, 41):
        np.testing.assert_array_equal(
            host.tick(sample(i), now_s=i / 30), policy.step(sample(i), now_s=i / 30)
        )
    host.call("dexfly_release")
    assert host.tick(sample(41), now_s=41 / 30) is None
    with pytest.raises(RuntimeError, match="eight"):
        host.call("dexfly_activate")
    for s, t in history:
        host.observe_pregrasp(s, t)
    host.call("dexfly_activate")
    with pytest.raises(ValueError):
        host.tick(sample(8), now_s=5)
    assert not host.call("dexfly_status")["button"]


def test_release_between_ticks():
    from dexfly_interface.agent_harness import DexFlyGraspTool

    tool = DexFlyGraspTool(ROOT / "checkpoints/joint_prompt/seed42/student.pt")
    tool.select_grasp(1)
    tool.activate()
    first = tool.tick(np.zeros(107))
    tool.tick(np.ones(107))
    tool.release()
    tool.activate()
    np.testing.assert_array_equal(tool.tick(np.zeros(107)), first)


def test_invalid_prompt_preserves_history():
    from dexfly_interface.inference import StudentRuntime, unified_joint_packet

    runtime = StudentRuntime(ROOT / "checkpoints/mask_mixed/final/student.pt")
    packet = unified_joint_packet(np.zeros(22), np.ones(5))
    runtime.step(np.zeros(107), packet=packet)
    packet["joint_mask"].zero_()
    packet["tip_mask"].fill_(1)  # Inactive modality
    with pytest.raises(ValueError, match="valid target"):
        runtime.step(np.ones(107), packet=packet)
    assert len(runtime.frames) == 1
    packet["modality_mask"][0, 0] = 0
    packet["modality_mask"][0, 2] = 1
    packet["contact_mask"][0, 0, 0] = 1
    runtime.step(np.ones(107), packet=packet)  # A valid negative contact label
    assert len(runtime.frames) == 2


def test_first_frame_closure(tmp_path):
    from dexfly_interface.button_grasp import ReferenceGrasp

    path = tmp_path / "reference.npz"
    np.savez(
        path,
        joint_pos=np.stack((np.zeros(22), np.ones(22))),
        root_pos_w=np.zeros((2, 3)),
        root_quat_wxyz=np.tile([1, 0, 0, 0], (2, 1)),
        phase=["CLOSE", "HOLD"],
        timestamps_s=[0, 1 / 30],
    )
    ref = ReferenceGrasp(path)
    np.testing.assert_array_equal(ref.anchor_q, ref.q[0])
