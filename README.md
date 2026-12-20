# DexFly

![DexFly system overview](assets/dexfly_head.png)

DexFly is a learned finger-control interface for dexterous grasping. An operator, grasp planner, or agent guides the wrist and supplies a grasp prompt; the policy uses recent joint motion and fingertip forces to command 22 finger joints at 30 Hz. See the [DexFly project page](https://ruoqu.cc/dexfly/) for the system and demonstrations.

This repository contains the simulation training pipeline, pretrained student models, and a Python inference interface. The training implementation is adapted from [Dex-X Lab](https://github.com/gcfy63821/dexx_lab) and extended here for a free-wrist hand, goal prompts, masked finger targets, and paired right/left distillation. The code runs independently of our research workspace.

## Repository map

| Path | Contents |
| --- | --- |
| `scripts/` | Public commands for data preparation, teacher training, distillation, and student training |
| `src/dexfly_interface/` | Simulation, policy, data, and inference implementation |
| `deploy/` | Example of pregrasp → button activation → student inference on a recorded feedback trace |
| `agent_tools/` | Callable Agent tool example for pose lookup, goal selection, and policy activation |
| `data/` | Dataset format and source instructions; large datasets are downloaded separately |
| `assets/` | Free-wrist Sharpa hand model and provenance |
| `checkpoints/` | Shipped teacher and student weights, with model-specific input specifications |
| `docs/` | Setup, training, and inference guides |
| `tests/` | CPU checks for checkpoint loading, prompt masking, training updates, and button state |

## Get started

Use Python 3.11 and a compatible Isaac Sim / Isaac Lab installation for simulation. Inference and data preparation can run without Isaac. See [setup](docs/SETUP.md) for dependencies and [training](docs/TRAINING.md) for the full commands.

```bash
python -m pip install -e .
python scripts/prepare_data.py \
  --cleaned-root /path/to/dexonomy-sharpa \
  --output runs/data --seed 42
python -m pytest -q tests
```

The prepared data contains pure-hand Dexonomy grasp references: 22 finger joints, an externally controlled wrist trajectory, and object assets. The converter reads the public DexX-Force archive, but it also needs a matching prepared object-asset manifest. The previously prepared 8,871-reference research pool is larger than the currently public DexX-Force subset, so the public archive alone does not reproduce that pool. See [data](data/README.md).

## Train and use the policies

The teacher learns physical interaction in simulation. Its actions supervise a student that reads local hand feedback and a grasp goal. The joint-prompt student can then be continued with grasp reinforcement learning. Masked-goal students accept selected finger targets, and paired distillation trains separate right and left policies from right-hand physical rollouts.

```text
DexX-Force → hand-only references → teacher → student distillation
                                               ├─ joint-prompt continuation
                                               ├─ masked-goal students
                                               └─ paired right/left students
```

Start with [training](docs/TRAINING.md). [Checkpoint documentation](checkpoints/README.md) lists the shipped models and the input each one expects. [Inference documentation](docs/INFERENCE.md) shows how to send a pregrasp pose, activate the policy with a button, and keep wrist control outside the finger policy. The [agent tool example](agent_tools/README.md) exposes the pose banks and frozen joint-prompt policy through callable tools, including a linear 0–100% pregrasp closure option.

The packaged checkpoints come from earlier training runs. Preparing a new dataset or running these commands does not turn those checkpoints into weights trained on the new split. A new training run must save its own outputs and report its own evaluation.

## Verification

CPU tests load the shipped student weights and check action output, prompt masks, joint-goal normalization, button reset, masked-student updates, and paired right/left optimizer resume. The data loader has read 8,871 references in the previously prepared research pool and prepared a 64-task training list plus a 256-task evaluation list.

A new Isaac run from this repository has not finished: the current PPU host failed during CUDA/Vulkan initialization, before creating an environment. The earlier simulation recipe ran on PRO 5000 hardware; this repository's full training commands still need an end-to-end check on an Isaac-compatible GPU host. No new grasp success numbers are claimed here.

## Attribution and license

DexFly training code was adapted from [Dex-X Lab](https://github.com/gcfy63821/dexx_lab). The repository code is under the [MIT License](LICENSE); third-party code, robot assets, data, and checkpoints have separate provenance in [third-party notices](THIRD_PARTY_NOTICES.md), [assets](assets/ASSETS.md), and [checkpoints](checkpoints/README.md).
