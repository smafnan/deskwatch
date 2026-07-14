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
MIN_SEGMENT_S = 30
COVERED_CONFIRM_TICKS = 2
DARK_CONFIRM_TICKS = 2
COVERED_CLEAR_TICKS = 3
SESSION_GAP_S = 5 * 60
TOAST_MIN_SESSION_S = 10 * 60
INTENT_EXPIRY_S = 10 * 60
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
    pose_weights: str = "yolo11n-pose.pt"
    object_weights: str = "yolo11n.pt"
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
    def load(cls, data_dir: Path) -> "Config":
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
