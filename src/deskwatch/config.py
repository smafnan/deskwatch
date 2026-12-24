"""DeskWatch configuration: a single JSON file in the data directory."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from . import paths

# Tick cadence and FSM constants live here so the tests and the FSM agree.
TICK_S = 1.0
WINDOW_TICKS = 10
COMMIT_FRACTION = 0.70
AWAY_CONSECUTIVE_S = 60
#: A sighting this short, alone in an otherwise empty stretch, does not restart
#: the away countdown: it is the detector mistaking something for a person far
#: more often than someone coming back for a single second. Two ticks in a row
#: are someone coming back. NOT TUNED ON REAL FOOTAGE -- it is the smallest
#: value that stops a rare false sighting from keeping an empty room occupied.
AWAY_IGNORED_SIGHTING_TICKS = 1
MIN_SEGMENT_S = 30
COVERED_CONFIRM_TICKS = 2
DARK_CONFIRM_TICKS = 2
COVERED_CLEAR_TICKS = 3
HEARTBEAT_S = 60
NO_DATA_GAP_S = 150
WEB_HOST = "127.0.0.1"
WEB_PORT = 8752


@dataclass
class Zone:
    """A named, typed polygon in normalised 0-1 coordinates."""

    name: str
    kind: str  # a ZoneKind value
    polygon: list[list[float]] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.polygon) >= 3


@dataclass
class Config:
    camera_index: int = 0
    #: Named zones the user drew during calibration.
    zones: list[dict] = field(default_factory=list)

    # Detection
    pose_weights: str = "yolo26n-pose.pt"
    object_weights: str = "yolo26n.pt"
    #: Face and hand models for the Live page's finer detail. Both optional:
    #: a missing file just means that detail is not shown.
    face_model: str = "face_landmarker.task"
    hand_model: str = "gesture_recognizer.task"
    #: What runs the two YOLO models. "auto" uses OpenVINO on the AI chip
    #: (NPU) if there is one, else the graphics chip, else the processor.
    #: "npu", "gpu" and "cpu" pick one; "off" is plain PyTorch, as before.
    accelerator: str = "auto"
    person_confidence: float = 0.5
    object_confidence: float = 0.35
    max_capture_width: int = 1280
    max_capture_height: int = 720

    # Covered / dark thresholds, measured on a 160x120 grayscale copy.
    covered_mean_max: float = 12.0
    covered_std_max: float = 4.0
    dark_mean_max: float = 35.0
    dark_std_min: float = 4.0

    # Web
    web_host: str = WEB_HOST
    web_port: int = WEB_PORT

    hotkey_enabled: bool = True

    # Live: how often the tracker looks between its once-a-second records.
    #: False switches the fast look off entirely: once a second, as before.
    live_enabled: bool = True
    #: Looks per second while someone has the Live page open. A webcam gives
    #: thirty pictures a second; asking for more changes nothing.
    live_fps: float = 30.0
    #: Looks per second with nobody watching the page. Enough to time a glance
    #: to a fraction of a second, for a fraction of the processor.
    live_fps_background: float = 8.0
    #: Looks per second when the room is empty.
    live_fps_empty: float = 2.0
    #: The size of picture the pose model is shown on those in-between looks.
    #: The once-a-second record still uses the model's full size.
    live_imgsz: int = 384
    #: Read the eyes, blinks and mouth with the face model on each look.
    live_face: bool = True
    #: Look for hands and hand gestures, this many times a second.
    live_hands: bool = True
    live_hands_fps: float = 6.0
    @property
    def is_calibrated(self) -> bool:
        return any(len(z.get("polygon", [])) >= 3 for z in self.zones)

    def zone_objects(self) -> list[Zone]:
        return [
            Zone(name=z["name"], kind=z["kind"], polygon=z["polygon"])
            for z in self.zones
            if len(z.get("polygon", [])) >= 3
        ]

    @classmethod
    def load(cls, data_dir: Path) -> Config:
        path = paths.config_path(data_dir)
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def save(self, data_dir: Path) -> None:
        path = paths.config_path(data_dir)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        tmp.replace(path)
