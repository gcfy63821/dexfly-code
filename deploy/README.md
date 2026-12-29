# Deploy the right-hand joint-prompt student

Use [GraspDeployment](../src/dexfly_interface/deployment.py) to turn measured Sharpa feedback into 22 absolute joint position targets in radians. The host controls the wrist, reads the SDK, handles the button and owns all actuator writes. The adapter runs on CPU with the published seed 42 joint-prompt checkpoint. It requires neither Isaac Lab nor the Sharpa SDK for replay.

## Run an offline example

From the repository root with Python 3.11, run

```bash
python -m pip install -e .
python deploy/replay.py --grasp 1 --output /tmp/grasp.npz
```

The example uses the open pregrasp for grasp 1, a stationary hand and zero forces. Expect `1_Large_Diameter policy steps 30 hold steps 5`. This checks the control sequence. Grasp success requires physical interaction.

## Connect a feedback stream

Use one controller per right hand. Match your driver order to `policy.joint_names`. The [pose bank](../src/dexfly_interface/data/dexonomy31_q_context.json) provides 31 paired pregrasps and joint goals.

```python
from collections import deque
from dexfly_interface.agent_harness import PoseBank
from dexfly_interface.deployment import GraspDeployment
from dexfly_interface.sharpa import HandSample

policy = GraspDeployment("checkpoints/joint_prompt/seed42/student.pt")
pose = PoseBank(joint_names=policy.joint_names).preview(1)
pre = pose.pregrasp_q_rad
history = deque(maxlen=8)

def on_feedback(sample: HandSample, observed_s: float, pressed: bool):
    """Call once per fresh 30 Hz sample. None leaves control with the host."""
    if not pressed:
        if policy.mode != "idle":
            policy.reset()
            history.clear()
            return None
        history.append((sample, observed_s))
        return None
    if policy.mode == "idle":
        policy.start(goal_q=pose.prompt["q"], pregrasp_q=pre, history=history)
    return policy.step(sample)
```

1. Approach with the host's pregrasp controller. Start buffering after reaching the selected pregrasp. Pass the exact commanded pose as `pre` if you adjust closure or use `alignment_pregrasp_q`. Keep the original desired joint goal.
2. Enable takeover when eight consecutive samples are ready. Capture `observed_s` with `time.monotonic()` at acquisition. On press, the adapter replays those eight measurements internally. The first new measurement replaces the oldest frame for the first prediction.
3. While pressed, call once per fresh sample at 30 Hz. The first 30 calls run the policy. Call 30 supplies the target for the entire hold. Subsequent calls still check feedback freshness and joint deviation.
4. Handle release immediately in the host, including when feedback stops. Reset the policy and clear history on release, faults or pose changes. Resume buffering only after returning to pregrasp. A reset clears software state and sends no motion command.

For agent-driven grasp selection, use the [measured agent example](../interface/agent_tools/README.md#right-hand-deployment) with `real_hand=True`.

## Measurement conventions

| HandSample field | Shape | Convention |
| --- | --- | --- |
| q_rad, dq_rad_s | 22 each | Measured positions and velocities in checkpoint order, rad and rad/s |
| palm_twist | 6 | Palm-frame linear xyz in m/s then angular xyz in rad/s. Use zeros for a stationary wrist. |
| sdk_f6_xyz_N | 5 × 3 | Signed local elastomer forces in N, SDK order little, ring, middle, index, thumb |
| hand_time_s, wrist_time_s | scalar each | Host monotonic seconds. For a fixed wrist use the hand timestamp for both. |
| tactile_time_s | 5 | Timestamp per SDK force channel in the same clock domain |

For a moving wrist, use `dexfly_interface.sharpa.palm_twist_from_world` with a palm-to-world quaternion (wxyz) and world velocities at the palm origin. The adapter reverses SDK force rows once, rotates each force into the palm frame using measured joint angles and the bundled URDF, then clips each component in both frames to ±40 N and divides by 10. Supply all five valid channels.

## Compare a recorded trial

Save one trial as a numeric NPZ with one array per field above and an additional `observed_s` array. Each array has a leading time axis. Use the last eight pregrasp samples followed by the active samples through hold. For this CLI use the open pregrasp matching the selected grasp ID.

```bash
python deploy/replay.py --grasp 1 --trace trial.npz --output predictions.npz
```

Output row zero corresponds to input row eight. Compare `local_frame` first, then `target_q_rad` before any downstream driver processing.

| Local frame slice | Values |
| --- | --- |
| 0:22, 22:44 | Measured q and dq |
| 44:66 | Previous normalized action before smoothing |
| 66:72 | Palm twist |
| 72:87, 87:102 | Fingertip-local and palm forces, thumb first |
| 102:107 | Five valid channel flags |

Each of the eight frames receives the same 22D goal encoded as `(goal_q - offset) / scale` without clipping. The GRU runs over the full window on each policy step. The controller clips the normalized action to ±1 and computes

```text
nominal = offset + scale * action
target  = clip_to_joint_limits(0.4 * nominal + 0.6 * previous_target)
```

The first pregrasp replay step seeds the smoother with measured q. During pregrasp the action is the normalized, clipped pregrasp command. The adapter applies smoothing once and holds the final target unchanged. The [continuous button interface](../interface/README.md) instead leaves smoothing to its caller and runs inference throughout the press.

## Hardware integration checks

Verify joint ordering, signs, force bias, wrist frames and device-specific position, velocity and effort limits in a supervised setup. Compare recorded feedback offline before enabling writes. Keep a host watchdog, an independent stop and a tested release path. On exceptions, stop policy dispatch and invoke the host's safe handling procedure.

The adapter rejects future or stale measurements (hand/wrist over 250 ms, tactile over 1 s), non-advancing hand stamps, pregrasp gaps over 100 ms, and target deviations above 1.5 rad. These checks describe the reference adapter. Set the host watchdog and hardware limits for your own system.
