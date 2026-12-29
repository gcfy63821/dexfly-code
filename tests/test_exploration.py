"""Constrain teacher exploration before sampling and after each Adam step."""

from types import SimpleNamespace

import pytest
import torch

from dexfly_training.exploration import limit_teacher_std


@pytest.mark.parametrize("mode", ["scalar", "log"])
def test_project_teacher_noise_on_resume_and_update(mode):
    # Simulate a resume with low thumb and high pinky noise.
    values = torch.tensor([0.004, 0.3, 1.49])
    param = torch.nn.Parameter(values.log() if mode == "log" else values.clone())
    actor = SimpleNamespace(noise_std_type=mode, std=param, log_std=param)
    optimizer = torch.optim.Adam([param], lr=0.001)
    param.grad = torch.tensor([1.0, 0.0, -1.0])
    optimizer.step()
    before = optimizer.state[param]["step"].item()
    algo = SimpleNamespace(policy=actor, optimizer=optimizer)
    limit_teacher_std(algo, (0.03, 1.0))
    for i in range(3):
        std = param.exp() if mode == "log" else param
        torch.testing.assert_close(std, torch.tensor([0.03, 0.3, 1.0]))
        assert optimizer.state[param]["step"].item() == before + i
        optimizer.step()
    param.grad.neg_()
    for _ in range(8):
        optimizer.step()
    assert param[0] > (torch.tensor(0.03).log() if mode == "log" else 0.03)


@pytest.mark.parametrize("bounds", [(0, 1), (0.5, 0.1), (0.03, float("inf"))])
def test_invalid_teacher_noise_bounds(bounds):
    with pytest.raises(ValueError):
        limit_teacher_std(None, bounds)
