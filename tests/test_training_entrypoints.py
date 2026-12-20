"""Exercise the released masked-student update commands on a tiny replay."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from dexfly_interface.inference import unified_joint_packet


ROOT = Path(__file__).resolve().parents[1]


def test_masked_and_unified_update_commands(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    for arm, module in (("s1_masked_joint", "dexfly_interface.mask_update"),
                        ("u1_mixed", "dexfly_interface.unified_update")):
        output = tmp_path / arm
        command = [sys.executable, "-m", module, "--arm", arm, "--device", "cpu",
                   "--output-root", str(output)]
        subprocess.run(command + ["--round", "0"], env=env, check=True, capture_output=True)
        scene = output / "arms" / arm / "samples_r01_precontact"
        scene.mkdir()
        (scene / "complete.json").write_text("{}")
        (scene / "recipe.json").write_text(json.dumps({"manifest": "synthetic.json"}))
        samples = {"history": np.zeros((8, 8, 107), dtype=np.float32),
                   "teacher_action": np.zeros((8, 22), dtype=np.float32)}
        if arm == "s1_masked_joint":
            samples.update(goal_q=np.zeros((8, 22), dtype=np.float32),
                           finger_mask=np.ones((8, 5), dtype=np.float32))
        else:
            packet = unified_joint_packet(np.zeros(22), np.ones(5))
            samples.update({"goal_" + key: np.repeat(value.numpy(), 8, axis=0)
                            for key, value in packet.items()})
        np.savez(scene / "online_samples.npz", **samples)
        subprocess.run(command + ["--round", "1", "--modes", "precontact"],
                       env=env, check=True, capture_output=True)
        checkpoint = output / "arms" / arm / "round_01/student.pt"
        assert checkpoint.is_file()
        metadata = json.loads((checkpoint.parent / "training.json").read_text())
        assert metadata["reference_pool"] == ["synthetic.json"]
