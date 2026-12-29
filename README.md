# DexFly: Learning Interaction-Centric Dexterous Control with Sparse Prompts

## Training update · 2026-12-29

For the Sharpa right hand, we provide the example [deployment code](src/dexfly_interface/deployment.py) and a [step-by-step guide](deploy/README.md).

The previous release included a teacher trained in multiple stages and students for real hardware. Those runs used internal data, and the earlier training code was adapted from one stage of that workflow.

We revised and tested the training code. This update lets you [train DexFly from scratch](training/README.md#dexx-force-training) using the public [DexX-Force dataset](https://huggingface.co/datasets/Ruoqu/DexX-Force) and Dexonomy assets.

We tested teacher training on a single NVIDIA RTX PRO 5000 (72 GB) using [`teacher.yaml`](src/dexfly_training/configs/teacher.yaml). You can optionally continue training with [`full.yaml`](src/dexfly_training/configs/full.yaml) before distilling the teacher into a student and fine-tuning the student with reinforcement learning.

The [evaluation example](training/README.md#grasp-evaluation-from-pregrasp) reports lift and five-second hold success rates for 31 objects. You can also evaluate each object at three scales and six masses.


![DexFly system overview](assets/dexfly_head.png)

DexFly is a learned finger-control interface for dexterous grasping. An operator, grasp planner, or agent guides the wrist and supplies a grasp prompt; the policy uses recent joint motion and fingertip forces to command 22 finger joints at 30 Hz. See the [DexFly project page](https://ruoqu.cc/dexfly/) for the system and demonstrations.

Choose a starting point below.

| Part | What it contains | Start here |
| --- | --- | --- |
| [Training](training/README.md) | Dexonomy hand-only conversion, privileged teacher training, student distillation, joint-prompt continuation, and masked-goal training | `training/scripts/` and `src/dexfly_training/` |
| [Interface](interface/README.md) | Frozen student inference, pregrasp-to-button control, measured-trace replay, and an [Agent tool example](interface/agent_tools/README.md) | `interface/` and `src/dexfly_interface/` |
| [Real-hand deployment](deploy/README.md) | Sharpa feedback, measured pregrasp history, one second of policy control and fixed-target hold | `deploy/replay.py` and `src/dexfly_interface/deployment.py` |

The `dexfly_training` package contains the Isaac simulation environment and uses model and observation definitions from `dexfly_interface`. The `dexfly_interface` package runs frozen students independently. Robot assets and pretrained weights are in `assets/` and `checkpoints/`. Large datasets are downloaded separately. The training implementation is adapted from [Dex-X Lab](https://github.com/gcfy63821/dexx_lab) and extended for a free-wrist hand, goal prompts, masked finger targets, and paired right/left distillation.

## Install

Use Python 3.11. Simulation training also needs a compatible Isaac Sim / Isaac Lab environment. See [setup](docs/SETUP.md).

```bash
python -m pip install -e '.[dev]'
python -m pytest -q tests
```

For training, [prepare the public dataset](training/DATA.md) once, then follow the [training guide](training/README.md). To use a shipped policy, follow the [interface guide](interface/README.md). The [Agent tool example](interface/agent_tools/README.md) exposes pose lookup, grasp selection, button activation, and a linear 0–100% pregrasp closure option.

## Models and data

The teacher learns physical interaction in simulation. Its actions supervise a student that reads local hand feedback and a grasp goal. The joint-prompt student can then be continued with grasp reinforcement learning. Masked-goal students accept selected finger targets, and paired distillation trains separate right and left policies from right-hand physical rollouts. [Checkpoint documentation](checkpoints/README.md) lists the shipped models and their inputs.

The public dataset contains 2,954 Dexonomy references from 767 objects. The original research pool included 8,871 hand-only references from 867 objects. The shipped weights come from the earlier runs.

## Verification and provenance

CPU tests cover checkpoint loading, action output, prompt masks, button reset, masked-student updates, paired right/left optimizer resume, and the Agent tool. On an NVIDIA RTX PRO 5000 we ran teacher training and short checks of the full pipeline and reward switch. The complete 6,000-update schedule still needs a full run.

The repository code is under the [MIT License](LICENSE). Third-party code, robot assets, data, and checkpoints have separate provenance in [third-party notices](THIRD_PARTY_NOTICES.md), [assets](assets/ASSETS.md), and [checkpoints](checkpoints/README.md). The original [figure PDF](DexFly_Head.pdf) is also included.

## Citation

If you find DexFly useful in your research, please consider citing our work.

```bibtex
@techreport{chen2026dexfly,
  title       = {{DexFly}: Learning Interaction-Centric Dexterous Control with Sparse Prompts},
  author      = {Chen, Ruoqu and
                 Fu, Weili and
                 {Liangliang} and
                 Zhou, Tianxing and
                 Wang, Zihao and
                 Qiu, Mingwei and
                 Jing, Junqi and
                 Ruan, Feixiang and
                 Cao, Liu and
                 Fang, Jiaxin and
                 Sheng, Pingyue and
                 Wan, Weikang and
                 Gao, Yuxiang and
                 Xu, Mengdi},
  institution = {Tsinghua University},
  type        = {Technical Report},
  year        = {2026},
  url         = {https://ruoqu.cc/dexfly/}
}
```
