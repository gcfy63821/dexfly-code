"""Distill a student with masked joint, fingertip, or combined prompts."""
import argparse
import sys

from _entry import run


parser = argparse.ArgumentParser(description=__doc__, add_help=False)
parser.add_argument("--prompt", choices=("joint", "fingertip", "combined"))
known, rest = parser.parse_known_args()
if "--help" in rest or "-h" in rest:
    print(__doc__.strip())
    print("\nRequired: --prompt {joint,fingertip,combined} --teacher PATH "
          "--train-precontact PATH --output-root PATH --isaac-run PATH")
    print("Optional: --train-legacy PATH --contact-bank-precontact PATH "
          "--contact-bank-legacy PATH --base-checkpoint PATH "
          "--rounds N --seed N --device DEVICE")
    raise SystemExit(0)
if known.prompt is None and "--help" not in rest:
    parser.error("Specify --prompt joint, fingertip, or combined")
arm = {"joint": "s1_masked_joint", "fingertip": "s3_masked_tip",
       "combined": "u1_mixed"}.get(known.prompt, "s1_masked_joint")
sys.argv = [sys.argv[0], *rest]
run("dexfly_interface.mask_train", ["--arm", arm])
