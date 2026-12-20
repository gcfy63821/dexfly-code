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

Closure is linear in the 22 joint angles: `q_pre(p) = q_pre(0) + p/100 × (q_goal − q_pre(0))`. At 0%, the original pregrasp is used; at 100%, the pregrasp command equals the goal pose. Relative adjustments stop at 0% and 100%. The setting changes the button-off command and the pose returned after release; the policy goal and checkpoint stay fixed. Changes made while the policy is active take effect after release.

The built-in 31 grasp goals come from the RUA Dexonomy reference catalog and have right/left variants. They are intent examples, not certified successes on arbitrary objects. Generic open/tripod/power poses are bundled for the right hand only. The agent tool never starts hardware or calls the RUA device owner. The packaged checkpoint must be matched to the hand side and observation format described by `describe()`.
