"""Convert one YOLO model for OpenVINO. Run as a child process by ovrun.py:

    python -m deskwatch.ovexport <weights.pt> <height> <width> <target folder>

It is its own process because converting needs torch and Ultralytics, and the
tracker is lighter and quicker to start without them. Nothing is downloaded:
the weights are already on disk and automatic installs are switched off.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    weights, target = Path(argv[0]), Path(argv[3])
    shape = [int(argv[1]), int(argv[2])]

    from .detector import silence_ultralytics

    silence_ultralytics()
    from ultralytics import YOLO

    made = Path(YOLO(str(weights.resolve())).export(format="openvino", imgsz=shape, verbose=False))
    if made.resolve() != target.resolve():
        # Ultralytics names the folder after the weights alone. Ours also
        # carries the picture size, so two sizes can sit side by side.
        if target.exists():
            shutil.rmtree(target)
        made.replace(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
