"""Run the installed package or a source checkout with the same CLI."""
import runpy
import sys
from pathlib import Path


def run(module: str, extra: list[str] | None = None) -> None:
    source = Path(__file__).resolve().parents[1] / "src"
    sys.path.insert(0, str(source))
    if extra:
        sys.argv = [sys.argv[0], *extra, *sys.argv[1:]]
    runpy.run_module(module, run_name="__main__", alter_sys=True)
