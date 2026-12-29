# Inference and button interface

For the right-hand Sharpa teleoperation workflow, see [Real-hand deployment](../deploy/README.md). It includes measured pregrasp history, action smoothing and a fixed target after 30 policy steps.

`ReferenceGrasp` loads a pure-hand NPZ and derives the pregrasp hand pose and terminal joint goal. `ButtonGraspInterface` holds pregrasp with button 0, then uses the frozen student for button 1. Call `reset()` before each trial. The caller remains responsible for the wrist reference and for building the same calibrated 107D local feedback frame used in training. The interface outputs absolute 22D finger joint targets in radians; the actuator layer applies limits and smoothing.

```python
from dexfly_interface.button_grasp import ButtonGraspInterface, ReferenceGrasp

reference = ReferenceGrasp('/path/to/reference.npz')
pregrasp = reference.make_pregrasp(joint_names, joint_limits_rad)
control = ButtonGraspInterface('checkpoints/joint_prompt/seed42/student.pt', pregrasp, reference.goal_q)
control.reset()
for frame_index, local_frame in enumerate(feedback_frames):
    wrist_target = reference.wrist(frame_index)
    finger_target = control.step(local_frame, button_pressed[frame_index])
    send_targets(wrist_target, finger_target)
```

A measured-feedback trace can be replayed without Isaac:

```bash
python interface/examples/run_trace.py --checkpoint checkpoints/joint_prompt/seed42/student.pt \
  --reference /path/to/reference.npz --feedback /path/to/feedback.npz \
  --joint-limits /path/to/joint_limits.npz --output /path/to/actions.npz
```

`feedback.npz` needs `local_frame` of shape `[T,107]` and optionally `button` of shape `[T]`. `joint_limits.npz` needs `lower` and `upper` arrays of length 22. The output includes finger and wrist targets, button state, pregrasp, and goal. A replay does not close the simulation loop, so it does not measure grasp success. Use each checkpoint's documented prompt format and joint order; the example above is for the joint-prompt student.

For Agent-facing pose lookup and button control, see the [agent tool example](agent_tools/README.md).
