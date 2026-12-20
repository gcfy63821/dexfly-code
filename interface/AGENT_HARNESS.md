# Agent tool interface

See [agent_tools/README.md](agent_tools/README.md) for the release example and runnable command. The core `DexFlyGraspTool` is in `src/dexfly_interface/agent_harness.py`; `interface/agent_tools/harness.py` wraps it in a whitelist of named tool calls suitable for an Agent workspace.

The Agent selects a reference-derived grasp, sets a linear pregrasp closure percentage, and activates or releases the finger policy. A simulation host supplies measured 107D local feedback and calls `tick` at 30 Hz. The host owns wrist motion, physical state, actuator limits, and every command write. The interface returns desired finger positions in radians and does not directly control a robot.

The 31 grasp references are bundled under `src/dexfly_interface/data/` so the example can run without Dex RUA. Their origin is the existing Dexonomy reference catalog. This is a pose and policy invocation example; it does not claim that a selected grasp succeeds on a new object or that the existing RUA shadow feedback is a valid policy observation.
