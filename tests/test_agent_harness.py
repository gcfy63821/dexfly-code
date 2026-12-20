"""Agent host inference uses the same eight-frame action as direct DexFly replay."""
import json
from pathlib import Path

import numpy as np
import pytest

from dexfly_interface.agent_harness import DexFlyGraspTool, HandPoseBank, JointPromptPolicy, PoseBank
from dexfly_interface.inference import StudentRuntime

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / 'checkpoints/joint_prompt/seed42/student.pt'


def test_pose_bank_joint_order_and_selection(tmp_path):
    policy = JointPromptPolicy(CHECKPOINT)
    hand_poses = HandPoseBank(joint_names=policy.joint_names)
    assert {pose.name for pose in hand_poses.search()} == {'natural_open', 'sharpa_tripod', 'sharpa_power'}
    assert len(hand_poses.preview('sharpa_tripod').q_rad) == 22
    payload = {'units': 'radians', 'joint_names': list(policy.joint_names), 'goals': [
        {'grasp_id': '1_Large_Diameter', 'desired_q': policy.offset.tolist(),
         'pregrasp_q': np.zeros(22).tolist(), 'source_key': 'sample'}]}
    path = tmp_path / 'poses.json'
    path.write_text(json.dumps(payload))
    bank = PoseBank(path, joint_names=policy.joint_names)
    assert bank.preview(1).name == '1_Large_Diameter'
    assert len(bank.search(name='large')) == 1
    assert bank.search(name='tripod') == []
    with pytest.raises(ValueError, match='joint order'):
        PoseBank(path, joint_names=tuple(reversed(policy.joint_names)))


def test_host_history_matches_direct_step():
    policy = JointPromptPolicy(CHECKPOINT)
    runtime = StudentRuntime(CHECKPOINT)
    frames = np.random.default_rng(42).normal(0, 0.02, (8, 107)).astype(np.float32)
    goal = policy.offset + 0.1 * policy.scale
    for frame in frames:
        direct_q = runtime.step(frame, goal_q=goal)
    class Goal:
        q_rad = tuple(goal)
    normalized = policy.infer(frames, Goal())
    host_q = policy.offset + policy.scale * normalized
    np.testing.assert_allclose(host_q, direct_q, atol=1e-6, rtol=1e-6)


def test_agent_tool_button_flow():
    tool = DexFlyGraspTool(CHECKPOINT)
    assert len(tool.list_hand_poses()) == 3
    assert len(tool.list_grasps()) == 31
    selected = tool.select_grasp(1)
    base = np.asarray(selected.pregrasp_q_rad)
    goal = np.asarray(selected.prompt['q'])
    frame = np.zeros(107, dtype=np.float32)
    np.testing.assert_allclose(tool.tick(frame), base)
    midpoint = tool.set_pregrasp_closure(50)
    np.testing.assert_allclose(midpoint.pregrasp_q_rad, (base + goal) / 2, atol=1e-7)
    np.testing.assert_allclose(tool.tick(frame), midpoint.pregrasp_q_rad)
    tool.adjust_pregrasp_closure(70)
    np.testing.assert_allclose(tool.tick(frame), goal, atol=1e-6)
    np.testing.assert_allclose(tool.controller.goal_q, goal)
    assert tool.pregrasp_closure_percent == 100
    tool.adjust_pregrasp_closure(-200)
    np.testing.assert_allclose(tool.tick(frame), base)
    with pytest.raises(ValueError, match='0 to 100'):
        tool.set_pregrasp_closure(101)
    assert tool.pregrasp_closure_percent == 0
    tool.activate()
    target = tool.tick(frame)
    assert target.shape == (22,) and np.isfinite(target).all()
    tool.release()
    np.testing.assert_allclose(tool.tick(frame), base)
    tool.reset()
    with pytest.raises(RuntimeError, match='Select a grasp'):
        tool.tick(frame)


def test_agent_tool_named_closure_controls():
    from interface.agent_tools.harness import AgentToolHarness, TOOL_SCHEMAS

    harness = AgentToolHarness(CHECKPOINT)
    assert {'dexfly_set_pregrasp_closure', 'dexfly_adjust_pregrasp_closure'} <= {
        tool['name'] for tool in TOOL_SCHEMAS
    }
    selected = harness.call('dexfly_select_grasp', grasp_id=1, pregrasp_closure_percent=25)
    assert selected['pregrasp_closure_percent'] == 25
    assert harness.call('dexfly_status')['pregrasp_closure_percent'] == 25
    assert harness.call('dexfly_adjust_pregrasp_closure', delta_percent=10)['pregrasp_closure_percent'] == 35
    assert harness.call('dexfly_set_pregrasp_closure', percent=0)['pregrasp_closure_percent'] == 0
