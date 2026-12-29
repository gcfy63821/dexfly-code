# DexFly as an agent tool

This directory is a release example for giving an Agent access to DexFly grasp intent. `harness.py` exposes a small callable tool list. It uses `dexfly_interface.agent_harness.DexFlyGraspTool` and the bundled pose banks; no Dex RUA installation is required.

The Agent can inspect the policy, list the three generic right-hand poses, search the 31 reference-derived grasp prompts, select one, adjust pregrasp closure, and switch the button state between pregrasp and policy control. The host alone calls `tick(local_frame)` at 30 Hz and applies its returned 22 finger joint targets. The wrist path, collision checks, feedback calibration, limits, and actuator writes remain with the host. `select_grasp` returns the pregrasp joint pose; the host must reach it before activation.

```python
from interface.agent_tools.harness import AgentToolHarness, TOOL_SCHEMAS

harness = AgentToolHarness('checkpoints/joint_prompt/seed42/student.pt')
candidates = harness.call('dexfly_list_grasps', name='Large')
selected = harness.call('dexfly_select_grasp', grasp_id=candidates[0]['grasp_id'])
# Set an absolute percentage, or use relative open/close button actions.
selected = harness.call('dexfly_set_pregrasp_closure', percent=30)
selected = harness.call('dexfly_adjust_pregrasp_closure', delta_percent=10)
# Host moves to selected['pregrasp_q_rad'] and follows its wrist approach.
harness.call('dexfly_activate')
# On each 30 Hz host tick: q_target_rad = harness.tick(calibrated_local_frame_107)
```

The example can list its tool schemas and selected pose without a simulator:

```bash
python interface/agent_tools/example.py --checkpoint checkpoints/joint_prompt/seed42/student.pt \
  --pregrasp-closure-percent 30
```

To replay a real measured trace, add `--feedback trace.npz --output actions.npz`. The trace must contain `local_frame [T,107]` and `button [T]`. This is an inference check; replayed feedback does not react to policy actions, so it is not a grasp evaluation.

Closure is linear in the 22 joint angles: `q_pre(p) = q_pre(0) + p/100 × (q_goal − q_pre(0))`. At 0%, the original pregrasp is used; at 100%, the pregrasp command equals the goal pose. Relative adjustments stop at 0% and 100%. The setting changes the button-off command and the pose returned after release; the policy goal and checkpoint stay fixed. In the default mode, changes made while the policy is active take effect after release.

The built-in 31 grasp goals come from the RUA Dexonomy reference catalog and have right/left variants. They are intent examples, not certified successes on arbitrary objects. Generic open/tripod/power poses are bundled for the right hand only. The agent tool never starts hardware or calls the RUA device owner. The packaged checkpoint must be matched to the hand side and observation format described by `describe()`.

## Right-hand deployment

Set `real_hand=True` to use the [measured deployment controller](../../deploy/README.md) with the right-hand joint-prompt GRU. The default mode above continues to accept 107D frames. In measured mode the host supplies timestamped `HandSample` values and controls the approach and release.

```python
from interface.agent_tools.harness import AgentToolHarness

harness = AgentToolHarness("checkpoints/joint_prompt/seed42/student.pt", real_hand=True)
pose = harness.call("dexfly_select_grasp", grasp_id=1, pregrasp_closure_percent=30)
# The host reaches pose["pregrasp_q_rad"] and records eight fresh samples at 30 Hz.
for sample, observed_s in pregrasp_samples:
    harness.observe_pregrasp(sample, observed_s)
harness.call("dexfly_activate")
# On each fresh host tick, call harness.tick(sample) with the next HandSample.
# On button release, call harness.call("dexfly_release") immediately.
```

The host serializes tool calls and feedback ticks. While released, `tick` returns `None` and the host handles the return motion. Release before changing closure. After release, a pose change or a closure adjustment, collect eight new samples. A feedback error during takeover clears the button and history and propagates to the host for fault handling. The controller smooths targets for 30 steps and then holds the final target. Keep sending fresh measurements throughout the hold. Use `now_s` only for replay with recorded monotonic timestamps.
