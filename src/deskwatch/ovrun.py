"""Run the YOLO models through OpenVINO, on the graphics chip when there is one.

PyTorch on the processor takes about 45 ms to find a person in a webcam
picture. The same network, converted once and run by OpenVINO on an Intel AI
chip or graphics chip, takes 2 to 5 ms. That difference is what lets the Live
page follow a head thirty times a second instead of ten.

How it fits together:

  * `export_model` converts a `.pt` file for one picture size. It needs torch
    and Ultralytics, so it runs in a short-lived child process and the tracker
    itself never loads them.
  * `OvModel` loads the converted model and runs it. Only numpy, OpenCV and
    OpenVINO are involved.

Only the newer "end-to-end" models (YOLO26) are handled here: their output is
already a short list of finished boxes. Anything else is left to PyTorch.

Nothing here uses the network. OpenVINO's usage reporting lives in a separate
package (`openvino-telemetry`) that DeskWatch deliberately does not install.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

#: The models take pictures whose sides are multiples of this.
STRIDE = 32
#: The grey the picture is padded with, as Ultralytics does when training.
PAD_VALUE = 114
#: Converting a model takes a few seconds; anything this slow has hung.
EXPORT_TIMEOUT_S = 300
#: Where the compiled models are kept so the next start is quick.
CACHE_DIR_NAME = "openvino_cache"


#: Which models were built last time, so the next start can have them ready
#: before the camera is even open.
KNOWN_FILE = "models.json"


def remember(cache_dir: Path | None, weights: str, shape: tuple[int, int]) -> None:
    """Note that `weights` was run at `shape`, for the next start."""
    if cache_dir is None:
        return
    known = remembered(cache_dir)
    entry = [weights, shape[0], shape[1]]
    if entry in known:
        return
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache_dir / (KNOWN_FILE + ".tmp")
        tmp.write_text(json.dumps([*known, entry][-12:]), encoding="utf-8")
        tmp.replace(cache_dir / KNOWN_FILE)
    except OSError:
        log.debug("could not note the model size", exc_info=True)


def remembered(cache_dir: Path | None) -> list[list]:
    """[[weights file name, height, width], ...] from earlier runs."""
    if cache_dir is None:
        return []
    try:
        raw = json.loads((cache_dir / KNOWN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [
        e
        for e in raw
        if isinstance(e, list)
        and len(e) == 3
        and isinstance(e[0], str)
        and all(isinstance(v, int) and 0 < v <= 4096 for v in e[1:])
    ] if isinstance(raw, list) else []


def available_devices() -> list[str]:
    """What OpenVINO can run on here, e.g. ["CPU", "GPU"]. Empty without it."""
    try:
        import openvino as ov

        return list(ov.Core().available_devices)
    except Exception:  # not installed, or its libraries would not load
        log.debug("openvino is not usable", exc_info=True)
        return []


#: What "auto" tries, best first. The AI chip (NPU) is not the fastest for one
#: look, but it is the steadiest: measured on a Core Ultra laptop it took 4 to
#: 6 ms every single time, at any rhythm. The graphics chip was quicker when
#: kept busy (2 ms) and dozed off when it was not: at eight looks a second,
#: about one look in thirty waited half a second for it to wake up. A tracker
#: that looks a few times a second all day wants the steady one -- and leaves
#: the graphics chip to whatever is on the screen.
AUTO_ORDER = ("NPU", "GPU", "CPU")


def choose_device(wanted: str, devices: Sequence[str]) -> str | None:
    """The device to use for a config value of auto / npu / gpu / cpu / off."""
    wanted = (wanted or "auto").strip().lower()
    if wanted == "off" or not devices:
        return None
    names = {d.split(".")[0].upper() for d in devices}
    if wanted == "auto":
        return next((d for d in AUTO_ORDER if d in names), None)
    pick = wanted.upper()
    if pick in names:
        return pick
    # Asked for a chip this computer does not have: the processor always works.
    return "CPU" if "CPU" in names else None


def input_shape(frame_hw: tuple[int, int], size: int) -> tuple[int, int]:
    """The picture size a model should be built for: the frame shrunk so its
    longer side is `size`, each side rounded up to a multiple of the stride."""
    h, w = frame_hw
    scale = size / max(h, w)

    def up(v: float) -> int:
        return max(STRIDE, int(-(-round(v * scale) // STRIDE)) * STRIDE)

    return up(h), up(w)


def model_dir(weights: Path, shape: tuple[int, int]) -> Path:
    return weights.with_name(f"{weights.stem}_{shape[0]}x{shape[1]}_openvino_model")


def find_xml(folder: Path) -> Path | None:
    if not folder.is_dir():
        return None
    found = sorted(folder.glob("*.xml"))
    return found[0] if found and found[0].with_suffix(".bin").is_file() else None


def export_model(weights: Path, shape: tuple[int, int]) -> Path | None:
    """Convert `weights` for pictures of `shape`, in a child process.

    Returns the folder, or None when it could not be done (no torch, an old
    model, anything): the caller carries on with PyTorch.
    """
    target = model_dir(weights, shape)
    if find_xml(target) is not None:
        return target
    if getattr(sys, "frozen", False):
        # A packaged app has no Python to hand the conversion to: its own
        # program file is all there is. PyTorch runs the model instead.
        log.info("a packaged build cannot convert %s for OpenVINO", weights.name)
        return None
    env = dict(os.environ)
    env.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", YOLO_VERBOSE="false")
    command = [
        sys.executable,
        "-m",
        "deskwatch.ovexport",
        str(weights),
        str(shape[0]),
        str(shape[1]),
        str(target),
    ]
    try:
        done = subprocess.run(
            command,
            env=env,
            capture_output=True,
            text=True,
            timeout=EXPORT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        log.warning("converting %s for OpenVINO did not finish", weights.name, exc_info=True)
        return None
    if done.returncode != 0 or find_xml(target) is None:
        tail = (done.stderr or done.stdout or "").strip().splitlines()[-3:]
        log.warning(
            "could not convert %s for OpenVINO (exit %s): %s",
            weights.name,
            done.returncode,
            " | ".join(tail) or "no output",
        )
        return None
    return target


def is_end_to_end(folder: Path) -> bool:
    """True when the converted model's own notes say its output needs no
    further sorting-out. Read as text: this file is not worth a YAML parser."""
    try:
        text = (folder / "metadata.yaml").read_text(encoding="utf-8")
    except OSError:
        return False
    return any(line.strip() == "end2end: true" for line in text.splitlines())


def letterbox(frame: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, float, int, int]:
    """Shrink `frame` to fit `shape` and pad the rest grey.

    Returns the padded picture, the scale used, and the left and top padding,
    which is what is needed to put the model's answers back on the frame.
    """
    import cv2

    h, w = frame.shape[:2]
    th, tw = shape
    scale = min(th / h, tw / w)
    nh, nw = min(th, max(1, round(h * scale))), min(tw, max(1, round(w * scale)))
    small = frame if (nh, nw) == (h, w) else cv2.resize(
        frame, (nw, nh), interpolation=cv2.INTER_LINEAR
    )
    top, left = (th - nh) // 2, (tw - nw) // 2
    if (nh, nw) == (th, tw):
        return np.ascontiguousarray(small), scale, 0, 0
    canvas = np.full((th, tw, 3), PAD_VALUE, np.uint8)
    canvas[top : top + nh, left : left + nw] = small
    return canvas, scale, left, top


def decode(
    rows: np.ndarray,
    frame_hw: tuple[int, int],
    scale: float,
    left: int,
    top: int,
    confidence: float,
    classes: Sequence[int] | None = None,
) -> np.ndarray:
    """Turn an end-to-end model's rows into frame coordinates between 0 and 1.

    Each row is x1, y1, x2, y2, confidence, class, and for a pose model then
    17 keypoints as x, y, confidence. Positions arrive in padded-picture
    pixels; they leave as fractions of the frame.
    """
    rows = np.asarray(rows, dtype=np.float32)
    if rows.ndim == 3:
        rows = rows[0]
    keep = rows[:, 4] >= confidence
    if classes is not None:
        keep &= np.isin(rows[:, 5].astype(np.int32), np.asarray(list(classes), dtype=np.int32))
    out = rows[keep].copy()
    if not len(out):
        return out
    h, w = frame_hw
    sx, sy = 1.0 / (scale * w), 1.0 / (scale * h)
    out[:, [0, 2]] = np.clip((out[:, [0, 2]] - left) * sx, 0.0, 1.0)
    out[:, [1, 3]] = np.clip((out[:, [1, 3]] - top) * sy, 0.0, 1.0)
    if out.shape[1] > 6:
        out[:, 6::3] = (out[:, 6::3] - left) * sx
        out[:, 7::3] = (out[:, 7::3] - top) * sy
    # Most confident first, as the PyTorch path returns them.
    return out[np.argsort(-out[:, 4], kind="stable")]


class OvModel:
    """One converted model, compiled for one device and one picture size."""

    def __init__(self, folder: Path, device: str, cache_dir: Path | None = None) -> None:
        import openvino as ov
        from openvino.preprocess import ColorFormat, PrePostProcessor

        xml = find_xml(folder)
        if xml is None:
            raise FileNotFoundError(f"no converted model in {folder}")
        if not is_end_to_end(folder):
            raise ValueError(f"{folder.name} is not an end-to-end model")

        core = ov.Core()
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            core.set_property({"CACHE_DIR": str(cache_dir)})
        model = core.read_model(str(xml))
        shape = model.inputs[0].get_partial_shape()
        if shape.is_dynamic:
            raise ValueError(f"{folder.name} has no fixed picture size")
        _, _, h, w = (int(d.get_length()) for d in shape)
        self.shape = (h, w)

        # The camera's own bytes go in (blue-green-red, one byte each); turning
        # them into what the network expects happens on the device, not here.
        pre = PrePostProcessor(model)
        pre.input().tensor().set_element_type(ov.Type.u8).set_layout(
            ov.Layout("NHWC")
        ).set_color_format(ColorFormat.BGR)
        pre.input().model().set_layout(ov.Layout("NCHW"))
        pre.input().preprocess().convert_color(ColorFormat.RGB).convert_element_type(
            ov.Type.f32
        ).scale(255.0)
        model = pre.build()

        compiled = core.compile_model(model, device, {"PERFORMANCE_HINT": "LATENCY"})
        #: Where it really runs. Asked for by name above, so this is a check
        #: against a silent substitute, and what the log reports.
        self.devices = list(compiled.get_property("EXECUTION_DEVICES"))
        self.device_name = str(core.get_property(device, "FULL_DEVICE_NAME"))
        self._request = compiled.create_infer_request()
        # Run it once now: the first run is the slow one, and a model that is
        # going to fail should fail while loading, not in the middle of a tick.
        self._request.infer({0: np.zeros((1, h, w, 3), np.uint8)})

    def run(
        self,
        frame: np.ndarray,
        confidence: float,
        classes: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Rows for `frame`, positions as fractions of the frame."""
        picture, scale, left, top = letterbox(frame, self.shape)
        self._request.infer({0: picture[None]})
        rows = self._request.get_output_tensor(0).data
        return decode(rows, frame.shape[:2], scale, left, top, confidence, classes)
