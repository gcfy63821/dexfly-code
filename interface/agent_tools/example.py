"""Replay measured feedback through the agent tool example, without device I/O."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from interface.agent_tools.harness import AgentToolHarness, TOOL_SCHEMAS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--pose-bank', type=Path)
    parser.add_argument('--grasp-id', type=int, default=1)
    parser.add_argument('--pregrasp-closure-percent', type=float, default=0,
                        help='0 = reference pregrasp; 100 = goal hand pose')
    parser.add_argument('--feedback', type=Path, help='NPZ: local_frame [T,107], button [T]')
    parser.add_argument('--output', type=Path, help='Output NPZ: hand_target_rad [T,22]')
    args = parser.parse_args()
    harness = AgentToolHarness(args.checkpoint, pose_bank=args.pose_bank)
    selected = harness.call('dexfly_select_grasp', grasp_id=args.grasp_id,
                            pregrasp_closure_percent=args.pregrasp_closure_percent)
    print(json.dumps({'tools': TOOL_SCHEMAS,
                      'policy': harness.call('dexfly_describe'),
                      'selected': selected}, indent=2))
    if args.feedback is None:
        return
    if args.output is None:
        parser.error('--output is required with --feedback')
    with np.load(args.feedback, allow_pickle=False) as data:
        frames = np.asarray(data['local_frame'], dtype=np.float32)
        buttons = np.asarray(data['button'], dtype=bool)
    if frames.ndim != 2 or frames.shape[1] != 107 or buttons.shape != (len(frames),):
        raise ValueError('Expected local_frame [T,107] and button [T]')
    commands = []
    for frame, button in zip(frames, buttons, strict=True):
        if button and not harness.grasp.button:
            harness.call('dexfly_activate')
        elif not button and harness.grasp.button:
            harness.call('dexfly_release')
        commands.append(harness.tick(frame))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, hand_target_rad=np.stack(commands), button=buttons)
    print(args.output)


if __name__ == '__main__':
    main()
