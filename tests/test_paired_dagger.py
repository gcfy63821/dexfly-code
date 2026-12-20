"""Paired replay must preserve each hand's weights across a resume."""
from pathlib import Path

import torch

from dexfly_interface.dagger import DaggerLearner
from dexfly_interface.hand_symmetry import HandSymmetry
from dexfly_interface.paired_dagger import update_paired


ROOT = Path(__file__).resolve().parents[1]


def test_mirrored_update_and_independent_resume(tmp_path):
    right_saved = torch.load(ROOT / "checkpoints/paired/right_seed42/student.pt",
                             map_location="cpu", weights_only=False)
    left_saved = torch.load(ROOT / "checkpoints/paired/left_seed42/student.pt",
                            map_location="cpu", weights_only=False)
    right = DaggerLearner(right_saved, "cpu", capacity=16)
    left = DaggerLearner(left_saved, "cpu", capacity=16)
    left.replay = right.replay
    right.replay.add({"history": torch.zeros(4, 8, 129),
                      "target": torch.zeros(4, 22)})
    symmetry = HandSymmetry(ROOT / "assets/symmetry_mapping.yaml", "cpu")
    right_metrics, left_metrics = update_paired(right, left, symmetry,
                                                 epochs=1, batch_size=4)
    assert right_metrics["optimizer_steps"] == left_metrics["mirrored_optimizer_steps"] == 1
    right.save(tmp_path / "final", {})
    left.save(tmp_path / "left_final", {})
    replay_path = tmp_path / "replay.pt"
    right.save_replay(replay_path)
    resumed_right = DaggerLearner(torch.load(tmp_path / "final/student.pt", weights_only=False),
                                  "cpu", capacity=16)
    resumed_left = DaggerLearner(torch.load(tmp_path / "left_final/student.pt", weights_only=False),
                                 "cpu", capacity=16)
    resumed_left.replay = resumed_right.replay
    resumed_right.restore(tmp_path / "final", replay_path)
    resumed_left.restore(tmp_path / "left_final", replay_path)
    assert resumed_right.updates == resumed_left.updates == 1
    torch.testing.assert_close(resumed_left.student.input.weight,
                               left.student.input.weight, atol=0, rtol=0)
