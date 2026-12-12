"""Start a MotionBricks app on the AMD GPU without changing the upstream code.

    python run.py app.inbetweener_demo
    python run.py app.scene_preview --scene assets/scenes/soma_gym.scene.json

MB_SRC points at the MotionBricks clone (default: %USERPROFILE%/motionbricks-src/motionbricks).
MB_PROVIDER picks the ONNX Runtime provider: auto (default), dml or cpu.
"""

from __future__ import annotations

import logging
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get("MB_SRC", Path.home() / "motionbricks-src" / "motionbricks"))


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if not (SRC / "motionbricks").is_dir():
        raise SystemExit(f"MotionBricks clone not found: {SRC} (set MB_SRC)")

    sys.path[:0] = [str(HERE), str(SRC)]
    os.chdir(SRC)  # apps read assets/ relative to the repository root
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from mb_amd.ort_engine import install

    install()
    target = sys.argv[1]
    sys.argv = [target, *sys.argv[2:]]
    if target.endswith(".py"):
        script = (SRC / target).resolve()
        sys.path.insert(0, str(script.parent))  # docs/examples import their _rig helper
        runpy.run_path(str(script), run_name="__main__")
    else:
        runpy.run_module(target, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
