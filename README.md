# DexFly: Learning Interaction-Centric Dexterous Control with Sparse Prompts

Ruoqu Chen, Weili Fu, Liangliang, Tianxing Zhou, Zihao Wang, Mingwei Qiu, Junqi Jing,<br>
Feixiang Ruan, Liu Cao, Jiaxin Fang, Pingyue Sheng, Weikang Wan, Yuxiang Gao, Mengdi Xu

![DexFly system overview](assets/dexfly_head.png)

DexFly is a learned finger-control interface for dexterous grasping. An operator, grasp planner, or agent guides the wrist and supplies a grasp prompt; the policy uses recent joint motion and fingertip forces to command 22 finger joints at 30 Hz. See the [DexFly project page](https://ruoqu.cc/dexfly/) for the system and demonstrations.

This repository has two entry points:

| Part | What it contains | Start here |
| --- | --- | --- |
| [Training](training/README.md) | Dexonomy hand-only conversion, privileged teacher training, student distillation, joint-prompt continuation, and masked-goal training | `training/scripts/` and `src/dexfly_training/` |
| [Interface](interface/README.md) | Frozen student inference, pregrasp-to-button control, measured-trace replay, and an [Agent tool example](interface/agent_tools/README.md) | `interface/` and `src/dexfly_interface/` |

The `dexfly_training` package contains the Isaac simulation environment and uses model and observation definitions from `dexfly_interface`. The `dexfly_interface` package can load and run the frozen students without importing `dexfly_training`. Robot assets and pretrained weights are in `assets/` and `checkpoints/`. Large datasets are downloaded separately. The training implementation is adapted from [Dex-X Lab](https://github.com/gcfy63821/dexx_lab) and extended for a free-wrist hand, goal prompts, masked finger targets, and paired right/left distillation. This checkout does not import the research workspace.

## Install

Use Python 3.11. Inference and data preparation can run without Isaac; simulation training needs a compatible Isaac Sim / Isaac Lab environment. See [setup](docs/SETUP.md).

```bash
python -m pip install -e .
python -m pytest -q tests
```

To prepare training tasks, follow the [data guide](training/DATA.md), then run `training/scripts/prepare_data.py`. To use a shipped policy, follow the [interface guide](interface/README.md). The [Agent tool example](interface/agent_tools/README.md) exposes pose lookup, grasp selection, button activation, and a linear 0–100% pregrasp closure option.

## Models and data

The teacher learns physical interaction in simulation. Its actions supervise a student that reads local hand feedback and a grasp goal. The joint-prompt student can then be continued with grasp reinforcement learning. Masked-goal students accept selected finger targets, and paired distillation trains separate right and left policies from right-hand physical rollouts. [Checkpoint documentation](checkpoints/README.md) lists the shipped models and their inputs.

The previously prepared research pool contained 8,871 pure-hand references. The currently public DexX-Force subset is smaller and needs matching prepared object geometry; see the [data guide](training/DATA.md). Shipped checkpoints come from earlier training runs and are not weights trained on a newly converted public split.

## Verification and provenance

CPU tests cover checkpoint loading, action output, prompt masks, button reset, masked-student updates, paired right/left optimizer resume, and the Agent tool. A fresh Isaac training run from this standalone checkout has not finished on a compatible GPU host; no new grasp success result is claimed here.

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
