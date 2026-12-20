"""Distill teacher actions into a joint-prompt student."""
from _entry import run

run("dexfly_interface.distill_train", ["--algorithm", "dexx", "--context", "desired_q"])
