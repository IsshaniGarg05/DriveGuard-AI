"""Central configuration for DriveGuard AI."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Directory Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DISTRACTION_DATA_DIR = DATA_DIR / "distraction"
EYE_STATE_DATA_DIR = DATA_DIR / "eye_state"
YAWNING_DATA_DIR = DATA_DIR / "yawning"

MODELS_DIR = BASE_DIR / "models"
DISTRACTION_MODEL_PATH = MODELS_DIR / "distraction_model.keras"
EYE_STATE_MODEL_PATH = MODELS_DIR / "eye_state_model.keras"
YAWNING_MODEL_PATH = MODELS_DIR / "yawning_model.keras"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
FACE_LANDMARKER_TASK_PATH = MODELS_DIR / "face_landmarker.task"

OUTPUTS_DIR = BASE_DIR / "outputs"
GRAPHS_DIR = OUTPUTS_DIR / "graphs"
CONFUSION_MATRICES_DIR = OUTPUTS_DIR / "confusion_matrices"
REPORTS_DIR = OUTPUTS_DIR / "reports"
LOGS_DIR = OUTPUTS_DIR / "logs"

SETTINGS_OVERRIDE_PATH = OUTPUTS_DIR / "user_settings.json"

# Ensure core directories exist at import time
for _dir in (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    DISTRACTION_DATA_DIR,
    EYE_STATE_DATA_DIR,
    YAWNING_DATA_DIR,
    MODELS_DIR,
    GRAPHS_DIR,
    CONFUSION_MATRICES_DIR,
    REPORTS_DIR,
    LOGS_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Class Mappings & Constants
# ---------------------------------------------------------------------------
STATE_FARM_CLASSES: Dict[str, str] = {
    "c0": "Safe driving",
    "c1": "Texting - right",
    "c2": "Talking on the phone - right",
    "c3": "Texting - left",
    "c4": "Talking on the phone - left",
    "c5": "Operating the radio",
    "c6": "Drinking",
    "c7": "Reaching behind",
    "c8": "Hair and makeup",
    "c9": "Talking to passenger",
}

STATE_FARM_CLASS_CODES: List[str] = list(STATE_FARM_CLASSES.keys())

PHONE_DISTRACTION_CODES = {"c1", "c2", "c3", "c4"}
SEVERE_DISTRACTION_CODES = {"c1", "c2", "c3", "c4", "c7"}
MODERATE_DISTRACTION_CODES = {"c5", "c6", "c8", "c9"}

EYE_STATE_CLASSES: List[str] = ["Closed", "Open"]
YAWNING_CLASSES: List[str] = ["Not Yawning", "Yawning"]

DISTRACTION_IMG_SIZE = (224, 224)
EYE_IMG_SIZE = (96, 96)
YAWNING_IMG_SIZE = (128, 128)

SEED = 42

ACADEMIC_DISCLAIMER = (
    "Academic Prototype Disclaimer: DriveGuard AI is a university research and "
    "demonstration prototype. It is NOT a certified automotive or medical safety device "
    "and must not be relied upon as a primary safety system in real-world driving."
)


# ---------------------------------------------------------------------------
# Runtime Configuration Dataclass
# ---------------------------------------------------------------------------
@dataclass
class DriveGuardSettings:
    """Configurable thresholds and runtime parameters."""

    # Camera & Performance
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 24
    distraction_frame_stride: int = 3
    eye_frame_stride: int = 1
    yawn_frame_stride: int = 2
    mirror_webcam: bool = True

    # Geometric thresholds (configurable per driver / lighting)
    ear_threshold: float = 0.23
    mar_threshold: float = 0.60
    head_pitch_nod_deg: float = 18.0
    head_yaw_away_deg: float = 25.0
    head_pitch_away_deg: float = 22.0
    gaze_away_offset: float = 0.34

    # Temporal windows & event durations
    normal_blink_max_sec: float = 0.40
    long_blink_min_sec: float = 0.50
    prolonged_eye_closure_sec: float = 1.50
    long_blink_freq_threshold: int = 3
    yawn_min_duration_sec: float = 1.20
    head_nod_min_duration_sec: float = 1.00
    looking_away_min_sec: float = 1.80
    distraction_persistence_sec: float = 1.50
    perclos_window_sec: float = 30.0
    perclos_threshold: float = 0.25
    temporal_window_sec: float = 15.0

    # Model confidence & hysteresis
    eye_cnn_weight: float = 0.55
    ear_weight: float = 0.45
    eye_closed_prob_threshold: float = 0.55
    distraction_conf_threshold: float = 0.52
    yawn_prob_threshold: float = 0.60
    ema_alpha: float = 0.35

    # Risk scoring thresholds (0 - 100 scale)
    risk_low_max: float = 25.0
    risk_medium_max: float = 55.0
    risk_high_max: float = 80.0

    # Alerting
    alert_cooldown_sec: float = 6.0
    sound_enabled: bool = True
    voice_enabled: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DriveGuardSettings":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def load_settings() -> DriveGuardSettings:
    """Load persisted settings if present, otherwise return defaults."""
    if SETTINGS_OVERRIDE_PATH.exists():
        try:
            with SETTINGS_OVERRIDE_PATH.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            return DriveGuardSettings.from_dict(data)
        except Exception:
            pass
    return DriveGuardSettings()


def save_settings(settings: DriveGuardSettings) -> None:
    """Persist runtime settings to disk."""
    SETTINGS_OVERRIDE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SETTINGS_OVERRIDE_PATH.open("w", encoding="utf-8") as fh:
        json.dump(settings.to_dict(), fh, indent=2)
