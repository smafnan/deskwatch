"""YOLO pose + object detection.

Three rules hold this module together:

  * At runtime, models load from an absolute local file path, never from a bare
    model name -- a bare name makes Ultralytics fetch weights over the network,
    which would break the no-network guarantee.
  * Telemetry and settings-sync are switched off before Ultralytics is imported.
  * There are two ways to run the models, and the slow one always works. The
    quick way is OpenVINO (see ovrun.py), on an AI chip or graphics chip when
    there is one. If it is missing, or fails at any point, PyTorch takes over
    and the only thing lost is speed.

The only network access in the project is `deskwatch setup`, which downloads the
model files once, on purpose.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from . import ovrun
from .activities import OBJECT_CLASSES, DetectedObject, Person
from .posture import Keypoint, PostureResult, classify_posture

log = logging.getLogger(__name__)

POSE_WEIGHTS = "yolo26n-pose.pt"
OBJECT_WEIGHTS = "yolo26n.pt"
PERSON_CLASS_ID = 0
#: The picture size the models were trained at, used for the once-a-second look.
FULL_SIZE = 640


def silence_ultralytics() -> None:
    """Kill telemetry, auto-update and settings sync. Must run before import."""
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_VERBOSE", "false")
    # Ultralytics looks up two public DNS names when it is imported, to find
    # out whether it is online. This tells it not to ask: nothing here needs
    # the answer, and "no network after setup" has to include a DNS query.
    os.environ.setdefault("YOLO_OFFLINE", "true")
    try:
        from ultralytics import settings

        settings.update({"sync": False})
    except Exception:  # pragma: no cover - ultralytics internals vary
        log.debug("could not update ultralytics settings", exc_info=True)


class Perception:
    """Runs both models and returns people (with posture) and objects."""

    def __init__(
        self,
        pose_weights: Path,
        object_weights: Path,
        person_confidence: float = 0.5,
        object_confidence: float = 0.35,
        accelerator: str = "auto",
        cache_dir: Path | None = None,
    ) -> None:
        self.pose_weights = Path(pose_weights)
        self.object_weights = Path(object_weights)
        self.person_confidence = person_confidence
        self.object_confidence = object_confidence
        self.accelerator = accelerator
        self.cache_dir = cache_dir
        self._pose = None
        self._objects = None
        self._loaded = False
        #: The OpenVINO device in use ("GPU", "CPU", ...), or None for PyTorch.
        self._device: str | None = None
        #: Converted models, one for each (weights file, picture size).
        self._quick: dict[tuple[str, tuple[int, int]], ovrun.OvModel] = {}
        #: In words, for the log and the Live page.
        self.backend = "not loaded"

    def load(self) -> None:
        if self._loaded:
            return
        for path in (self.pose_weights, self.object_weights):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Model weights not found at {path}. "
                    "Run `uv run deskwatch setup` first (that is the one step "
                    "that uses the network)."
                )
        self._device = ovrun.choose_device(self.accelerator, ovrun.available_devices())
        if self._device is None:
            self._load_torch()
        else:
            # The converted models are built for the camera's picture size,
            # which is only known when the first frame arrives -- unless an
            # earlier run already met this camera, in which case the same
            # models are made ready now, before the camera is switched on.
            self.backend = f"OpenVINO on {self._device}"
            by_name = {p.name: p for p in (self.pose_weights, self.object_weights)}
            for name, h, w in ovrun.remembered(self.cache_dir):
                if name in by_name and self._device is not None:
                    self._build(by_name[name], (h, w))
        self._loaded = True

    def _load_torch(self) -> None:
        if self._pose is not None:
            return
        silence_ultralytics()
        from ultralytics import YOLO

        # Absolute paths, so ultralytics loads these files instead of resolving
        # a model name against its download cache.
        self._pose = YOLO(str(self.pose_weights.resolve()))
        self._objects = YOLO(str(self.object_weights.resolve()))
        self.backend = "PyTorch on the processor"
        log.info(
            "loaded pose model %s and object model %s (PyTorch)",
            self.pose_weights.name,
            self.object_weights.name,
        )

    # -- the quick way ---------------------------------------------------------

    def _quick_model(self, weights: Path, frame_hw: tuple[int, int], size: int):
        """The converted model for this picture size, building it on first use.
        None means "use PyTorch"."""
        if self._device is None:
            return None
        return self._build(weights, ovrun.input_shape(frame_hw, size))

    def _build(self, weights: Path, shape: tuple[int, int]):
        key = (weights.name, shape)
        model = self._quick.get(key)
        if model is not None:
            return model
        while self._device is not None:
            try:
                folder = ovrun.export_model(weights, shape)
                if folder is None:
                    raise RuntimeError("the model could not be converted")
                model = ovrun.OvModel(folder, self._device, self.cache_dir)
            except Exception as exc:
                self._step_down(f"{weights.name} at {shape[0]}x{shape[1]}: {exc}")
                continue
            self._quick[key] = model
            ovrun.remember(self.cache_dir, weights.name, shape)
            self.backend = f"OpenVINO on {self._device} ({model.device_name})"
            log.info(
                "loaded %s at %dx%d with OpenVINO on %s (%s)",
                weights.name,
                shape[1],
                shape[0],
                "+".join(model.devices),
                model.device_name,
            )
            return model
        return None

    def _step_down(self, why: str) -> None:
        """The quick way failed: try the processor, and after that PyTorch."""
        failed = self._device
        self._quick.clear()
        self._device = "CPU" if failed != "CPU" else None
        log.warning(
            "OpenVINO on %s failed (%s); using %s instead",
            failed,
            why,
            f"OpenVINO on {self._device}" if self._device else "PyTorch",
        )

    def perceive(
        self, frame
    ) -> tuple[list[Person], list[PostureResult], list[DetectedObject]]:
        """Everything, at full size: what the once-a-second record is built on."""
        people, postures = self.pose(frame)
        return people, postures, self.objects(frame)

    def pose(
        self, frame, imgsz: int | None = None
    ) -> tuple[list[Person], list[PostureResult]]:
        """People and their keypoints. `imgsz` shrinks the picture the model
        looks at: someone sitting at a webcam fills the frame, and finding
        them in a smaller picture is two to three times faster."""
        if not self._loaded:
            self.load()

        people: list[Person] = []
        postures: list[PostureResult] = []

        while (quick := self._quick_model(self.pose_weights, frame.shape[:2], imgsz or FULL_SIZE)):
            try:
                rows = quick.run(frame, self.person_confidence, (PERSON_CLASS_ID,))
            except Exception as exc:
                self._step_down(str(exc))
                continue
            for row in rows:
                points = row[6:].reshape(-1, 3)
                person = Person(
                    x1=float(row[0]),
                    y1=float(row[1]),
                    x2=float(row[2]),
                    y2=float(row[3]),
                    confidence=float(row[4]),
                    keypoints=tuple(
                        Keypoint(x=float(x), y=float(y), score=float(c)) for x, y, c in points
                    ),
                )
                people.append(person)
                postures.append(classify_posture(person.keypoints, person.aspect))
            return people, postures

        self._load_torch()
        h, w = frame.shape[:2]
        size = {} if imgsz is None else {"imgsz": imgsz}
        pose_results = self._pose.predict(
            frame,
            classes=[PERSON_CLASS_ID],
            conf=self.person_confidence,
            verbose=False,
            **size,
        )
        if pose_results:
            r = pose_results[0]
            kp_all = r.keypoints
            for i, box in enumerate(r.boxes):
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                keypoints: list[Keypoint] = []
                if kp_all is not None and i < len(kp_all.xy):
                    xy = kp_all.xy[i].tolist()
                    conf = (
                        kp_all.conf[i].tolist()
                        if kp_all.conf is not None
                        else [1.0] * len(xy)
                    )
                    keypoints = [
                        Keypoint(x=px / w, y=py / h, score=float(c))
                        for (px, py), c in zip(xy, conf, strict=False)
                    ]
                person = Person(
                    x1=x1 / w,
                    y1=y1 / h,
                    x2=x2 / w,
                    y2=y2 / h,
                    confidence=float(box.conf[0]),
                    keypoints=tuple(keypoints),
                )
                people.append(person)
                postures.append(classify_posture(person.keypoints, person.aspect))
        return people, postures

    def objects(self, frame, imgsz: int | None = None) -> list[DetectedObject]:
        if not self._loaded:
            self.load()

        objects: list[DetectedObject] = []
        wanted = tuple(OBJECT_CLASSES.keys())

        while (quick := self._quick_model(self.object_weights, frame.shape[:2], imgsz or FULL_SIZE)):
            try:
                rows = quick.run(frame, self.object_confidence, wanted)
            except Exception as exc:
                self._step_down(str(exc))
                continue
            for row in rows:
                name = OBJECT_CLASSES.get(int(row[5]))
                if name is not None:
                    objects.append(
                        DetectedObject(
                            name=name,
                            x1=float(row[0]),
                            y1=float(row[1]),
                            x2=float(row[2]),
                            y2=float(row[3]),
                            confidence=float(row[4]),
                        )
                    )
            return objects

        self._load_torch()
        h, w = frame.shape[:2]
        size = {} if imgsz is None else {"imgsz": imgsz}
        obj_results = self._objects.predict(
            frame,
            classes=list(wanted),
            conf=self.object_confidence,
            verbose=False,
            **size,
        )
        if obj_results:
            for box in obj_results[0].boxes:
                cls_id = int(box.cls[0])
                name = OBJECT_CLASSES.get(cls_id)
                if name is None:
                    continue
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                objects.append(
                    DetectedObject(
                        name=name,
                        x1=x1 / w,
                        y1=y1 / h,
                        x2=x2 / w,
                        y2=y2 / h,
                        confidence=float(box.conf[0]),
                    )
                )
        return objects


def resolve_weights(data_dir: Path, name: str) -> Path | None:
    p = data_dir / name
    return p if p.is_file() else None
