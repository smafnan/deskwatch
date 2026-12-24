"""YOLO pose + object detection.

Two rules hold this module together:

  * At runtime, models load from an absolute local file path, never from a bare
    model name -- a bare name makes Ultralytics fetch weights over the network,
    which would break the no-network guarantee.
  * Telemetry and settings-sync are switched off before Ultralytics is imported.

The only network access in the project is `deskwatch setup`, which downloads the
two weight files once, on purpose.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from .activities import OBJECT_CLASSES, DetectedObject, Person
from .posture import Keypoint, PostureResult, classify_posture

log = logging.getLogger(__name__)

POSE_WEIGHTS = "yolo11n-pose.pt"
OBJECT_WEIGHTS = "yolo11n.pt"
PERSON_CLASS_ID = 0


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
    ) -> None:
        self.pose_weights = Path(pose_weights)
        self.object_weights = Path(object_weights)
        self.person_confidence = person_confidence
        self.object_confidence = object_confidence
        self._pose = None
        self._objects = None

    def load(self) -> None:
        if self._pose is not None:
            return
        for path in (self.pose_weights, self.object_weights):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Model weights not found at {path}. "
                    "Run `uv run deskwatch setup` first (that is the one step "
                    "that uses the network)."
                )
        silence_ultralytics()
        from ultralytics import YOLO

        # Absolute paths, so ultralytics loads these files instead of resolving
        # a model name against its download cache.
        self._pose = YOLO(str(self.pose_weights.resolve()))
        self._objects = YOLO(str(self.object_weights.resolve()))
        log.info(
            "loaded pose model %s and object model %s",
            self.pose_weights.name,
            self.object_weights.name,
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
        if self._pose is None:
            self.load()

        h, w = frame.shape[:2]
        people: list[Person] = []
        postures: list[PostureResult] = []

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
        if self._objects is None:
            self.load()

        h, w = frame.shape[:2]
        size = {} if imgsz is None else {"imgsz": imgsz}
        objects: list[DetectedObject] = []
        obj_results = self._objects.predict(
            frame,
            classes=list(OBJECT_CLASSES.keys()),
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
