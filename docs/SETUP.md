# Setup

Use Python 3.11, PyTorch 2.4 or later, and `python -m pip install -e '.[dev]'` for inference and tests. Install the [data extras](../training/DATA.md) for download and geometry preparation. Run `python -m pytest -q tests` to check the packaged checkpoint readers and button interface.

Simulation training requires a compatible Isaac Sim and Isaac Lab installation on an NVIDIA GPU. Launch simulation scripts through that installation's Python launcher so `isaaclab` is available. The launcher path is supplied explicitly to the masked training driver with `--isaac-run`; other training scripts can be run using the Isaac Python executable. The exact Isaac versions used by the archived weights are not encoded in this release, so validate a short run on the target host before a full training job.

Put large datasets outside the Git checkout and pass their paths on the command line. The right-hand Sharpa USD bundled in `assets/` is the default robot model; verify its mesh and joint order in the target Isaac installation.

## DexX-Force simulation environment

The December 2026 release training checks used Python 3.11, Isaac Sim 5.1.0.0, the Isaac Lab extension reporting 0.54.2, PyTorch 2.7.0+cu128, rsl-rl-lib 3.0.1, tensordict 0.10.0, orjson 3.11.3, gymnasium 1.2.1 and tensorboard 2.20.0. Use the installation's normal Linux graphics runtime even in headless mode. No local graphics libraries are distributed here. Check the effective package versions inside the launcher environment, especially if another RSL-RL installation is present. For the [full training recipe](../training/README.md#dexx-force-training), supply a Bash Python launcher with `--isaac-run` or omit it when already running the simulator's Python.
