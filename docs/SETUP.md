# Setup

Use Python 3.11, PyTorch 2.4 or later, and `python -m pip install -e '.[dev]'` for CPU data preparation and inference. Run `python -m pytest -q tests` to check the packaged checkpoint readers and button interface.

Simulation training requires a compatible Isaac Sim and Isaac Lab installation on an NVIDIA GPU. Launch simulation scripts through that installation's Python launcher so `isaaclab` is available. The launcher path is supplied explicitly to the masked training driver with `--isaac-run`; other training scripts can be run using the Isaac Python executable. The exact Isaac versions used by the archived weights are not encoded in this release, so validate a short run on the target host before a full training job.

The repository does not need `dexhand_hoi_learning` on `PYTHONPATH`. Put large datasets outside the Git checkout and pass their paths on the command line. The right-hand Sharpa USD bundled in `assets/` is the default robot model; verify its mesh and joint order in the target Isaac installation.
