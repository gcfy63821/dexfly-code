"""Resume-capable online DAgger driver for masked joint or fingertip goals."""
import argparse
import json
import os
import subprocess
from pathlib import Path


def run(command, log, env):
    log.parent.mkdir(parents=True, exist_ok=True)
    log.with_suffix(".command.json").write_text(json.dumps(command, indent=2) + "\n")
    with log.open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True, env=env)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True, choices=("s1_masked_joint", "s3_masked_tip", "u1_mixed"))
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--train-precontact", type=Path, required=True)
    p.add_argument("--train-legacy", type=Path)
    p.add_argument("--contact-bank-precontact", type=Path)
    p.add_argument("--contact-bank-legacy", type=Path)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--base-checkpoint", type=Path, default=Path(__file__).resolve().parents[2] / "checkpoints/student_init/student.pt")
    p.add_argument("--isaac-run", type=Path, required=True,
                   help="Path to the Isaac Lab Python launcher on this host")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    if not 1 <= a.rounds <= 20:
        p.error("Rounds must be 1..20")
    env = os.environ.copy()
    unified = a.arm == "u1_mixed"
    if unified and (a.contact_bank_precontact is None or (a.train_legacy and a.contact_bank_legacy is None)):
        p.error("u1_mixed needs a frozen teacher contact bank for each training mode")
    update_module = "dexfly_interface.unified_update" if unified else "dexfly_interface.mask_update"
    collect_module = "dexfly_interface.unified_collect" if unified else "dexfly_interface.mask_collect"
    package_src = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join((package_src, env.get("PYTHONPATH", "")))
    root = a.output_root / "arms" / a.arm
    root.mkdir(parents=True, exist_ok=True)
    logs = a.output_root / "logs"
    initial = root / "round_00/student.pt"
    if not initial.exists():
        run(["bash", str(a.isaac_run), "-m", update_module, "--arm", a.arm,
             "--round", "0", "--device", "cpu", "--output-root", str(a.output_root),
             "--base-checkpoint", str(a.base_checkpoint)], logs / f"{a.arm}_init.log", env)
    modes = {"precontact": a.train_precontact}
    if a.train_legacy:
        modes["legacy"] = a.train_legacy
    checkpoint = initial
    offset = 0
    for round_index in range(1, a.rounds + 1):
        beta = (1.0, .75, .5, .25, 0.0)[(round_index - 1) // 4]
        for mode, manifest in modes.items():
            folder = root / f"samples_r{round_index:02d}_{mode}"
            complete = folder / "complete.json"
            if not complete.exists():
                if folder.exists():
                    raise RuntimeError(f"Incomplete collector directory: {folder}")
                command = ["bash", str(a.isaac_run), "-m", collect_module,
                           "--manifest", str(manifest), "--checkpoint", str(checkpoint),
                           "--teacher", str(a.teacher), "--arm", a.arm,
                           "--round", str(round_index), "--beta", str(beta),
                           "--seed", str(a.seed), "--common-step-offset", str(offset),
                           "--output", str(folder), "--headless"]
                if unified:
                    bank = a.contact_bank_precontact if mode == "precontact" else a.contact_bank_legacy
                    command.extend(("--contact-bank", str(bank)))
                run(command, logs / f"{a.arm}_r{round_index:02d}_{mode}.log", env)
            result = json.loads(complete.read_text())
            offset = result["next_common_step_offset"]
        trained = root / f"round_{round_index:02d}/student.pt"
        if not trained.exists():
            command = ["bash", str(a.isaac_run), "-m", update_module,
                       "--arm", a.arm, "--round", str(round_index), "--device", a.device,
                       "--output-root", str(a.output_root), "--base-checkpoint", str(a.base_checkpoint),
                       "--modes", *modes]
            run(command, logs / f"{a.arm}_r{round_index:02d}_update.log", env)
        checkpoint = trained
    print(json.dumps({"arm": a.arm, "rounds": a.rounds, "checkpoint": str(checkpoint)}))


if __name__ == "__main__":
    main()
