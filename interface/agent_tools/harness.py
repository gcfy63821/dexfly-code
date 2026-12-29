"""Example agent tool surface around the frozen DexFly grasp controller.

Agent calls change intent or button state. A separate host owns every
30 Hz feedback/control tick and every wrist or finger actuator write.
"""
from dataclasses import asdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from dexfly_interface.agent_harness import DexFlyGraspTool


TOOL_SCHEMAS = [
    {'name': 'dexfly_describe', 'description': 'Describe the loaded hand policy and required feedback',
     'parameters': {'type': 'object', 'properties': {}}},
    {'name': 'dexfly_list_hand_poses', 'description': 'List generic open, tripod, and power hand poses',
     'parameters': {'type': 'object', 'properties': {'name': {'type': 'string'}}}},
    {'name': 'dexfly_list_grasps', 'description': 'Search 31 reference-derived grasp prompts',
     'parameters': {'type': 'object', 'properties': {'grasp_id': {'type': 'integer'},
                                                   'name': {'type': 'string'}}}},
    {'name': 'dexfly_select_grasp', 'description': 'Select a grasp and return its pregrasp pose and goal',
     'parameters': {'type': 'object', 'properties': {'grasp_id': {'type': 'integer'},
                                                   'pregrasp_closure_percent': {'type': 'number', 'minimum': 0, 'maximum': 100}},
                    'required': ['grasp_id']}},
    {'name': 'dexfly_set_pregrasp_closure', 'description': 'Set linear pregrasp closure: 0% reference pregrasp, 100% goal pose',
     'parameters': {'type': 'object', 'properties': {'percent': {'type': 'number', 'minimum': 0, 'maximum': 100}},
                    'required': ['percent']}},
    {'name': 'dexfly_adjust_pregrasp_closure', 'description': 'Open or close the pregrasp by a relative percentage',
     'parameters': {'type': 'object', 'properties': {'delta_percent': {'type': 'number'}},
                    'required': ['delta_percent']}},
    {'name': 'dexfly_activate', 'description': 'Switch from pregrasp command to policy finger control',
     'parameters': {'type': 'object', 'properties': {}}},
    {'name': 'dexfly_release', 'description': 'Return to the selected pregrasp command',
     'parameters': {'type': 'object', 'properties': {}}},
    {'name': 'dexfly_status', 'description': 'Read selected grasp and button state',
     'parameters': {'type': 'object', 'properties': {}}},
]


class AgentToolHarness:
    def __init__(self, checkpoint, *, pose_bank=None, device='cpu', hand_side='right', real_hand=False):
        self.grasp = DexFlyGraspTool(
            checkpoint, pose_bank=pose_bank, device=device, hand_side=hand_side, real_hand=real_hand
        )

    def call(self, name, **args):
        if name == 'dexfly_describe':
            return self.grasp.describe()
        if name == 'dexfly_list_hand_poses':
            return [asdict(row) for row in self.grasp.list_hand_poses(**args)]
        if name == 'dexfly_list_grasps':
            return [asdict(row) for row in self.grasp.list_grasps(**args)]
        if name == 'dexfly_select_grasp':
            return asdict(self.grasp.select_grasp(**args))
        if name == 'dexfly_set_pregrasp_closure':
            return asdict(self.grasp.set_pregrasp_closure(**args))
        if name == 'dexfly_adjust_pregrasp_closure':
            return asdict(self.grasp.adjust_pregrasp_closure(**args))
        if name == 'dexfly_activate':
            self.grasp.activate()
            return self.call('dexfly_status')
        if name == 'dexfly_release':
            self.grasp.release()
            return self.call('dexfly_status')
        if name == 'dexfly_status':
            return {'selected_grasp': None if self.grasp.selected is None
                    else self.grasp.selected.grasp_id, 'button': self.grasp.button,
                    'pregrasp_closure_percent': self.grasp.pregrasp_closure_percent}
        raise KeyError(f'Unknown agent tool: {name}')

    def observe_pregrasp(self, sample, observed_s):
        self.grasp.observe_pregrasp(sample, observed_s)

    def tick(self, local_frame, *, now_s=None):
        """Host only. Measured mode returns None while the host controls pregrasp."""
        return self.grasp.tick(local_frame, now_s=now_s)

    def reset(self):
        """Host-only per-trial reset."""
        self.grasp.reset()
