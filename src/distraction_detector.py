"""Real-time upper-body distraction classifier (State Farm 10-class CNN / MobileNetV2)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from config import (
    DISTRACTION_IMG_SIZE,
    DISTRACTION_MODEL_PATH,
    MODEL_METADATA_PATH,
    STATE_FARM_CLASSES,
    STATE_FARM_CLASS_CODES,
)
from utils.metrics import load_model_metadata


@dataclass
class DistractionPrediction:
    """Single-frame upper-body distraction prediction."""

    available: bool
    class_code: str
    class_label: str
    confidence: float
    probabilities: np.ndarray
    probabilities_dict: Dict[str, float]
    latency_ms: float
    error_message: Optional[str] = None


class DistractionDetector:
    """Loads the trained distraction Keras model once and runs upper-body inference."""

    def __init__(self, model_path=DISTRACTION_MODEL_PATH) -> None:
        self.model_path = model_path
        self.model = None
        self.architecture: str = "Unavailable"
        self.class_codes = list(STATE_FARM_CLASS_CODES)
        self.load_error: Optional[str] = None
        self._load_model()

    def _load_model(self) -> None:
        if not self.model_path.exists():
            self.load_error = (
                f"Distraction model not found at {self.model_path}. "
                "Train with `python -m training.train_distraction` after supplying State Farm dataset."
            )
            return
        try:
            import tensorflow as tf

            self.model = tf.keras.models.load_model(self.model_path, compile=False)
            meta = load_model_metadata(MODEL_METADATA_PATH).get("distraction", {})
            self.architecture = meta.get("best_architecture", "Saved Keras Model")
            codes = meta.get("class_codes")
            if isinstance(codes, list) and len(codes) == len(STATE_FARM_CLASS_CODES):
                self.class_codes = codes
        except Exception as exc:
            self.model = None
            self.load_error = f"Failed to load distraction model: {exc}"

    @property
    def is_available(self) -> bool:
        return self.model is not None

    @staticmethod
    def preprocess_frame(
        bgr_frame: np.ndarray,
        target_size: Tuple[int, int] = DISTRACTION_IMG_SIZE,
    ) -> np.ndarray:
        """Resize full upper-body frame (no face-only crop) and normalize to [0, 1]."""
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, target_size, interpolation=cv2.INTER_AREA)
        arr = resized.astype(np.float32) / 255.0
        return np.expand_dims(arr, axis=0)

    def predict(self, bgr_frame: np.ndarray) -> DistractionPrediction:
        """Predict 10-class driving behaviour from full upper-body BGR frame."""
        if self.model is None:
            uniform = np.zeros(len(self.class_codes), dtype=np.float32)
            uniform[0] = 1.0
            return DistractionPrediction(
                available=False,
                class_code="c0",
                class_label=STATE_FARM_CLASSES["c0"],
                confidence=0.0,
                probabilities=uniform,
                probabilities_dict={STATE_FARM_CLASSES[c]: 0.0 for c in self.class_codes},
                latency_ms=0.0,
                error_message=self.load_error,
            )

        t0 = time.perf_counter()
        batch = self.preprocess_frame(bgr_frame)
        preds = self.model(batch, training=False).numpy()[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Ensure valid probability simplex
        preds = np.asarray(preds, dtype=np.float32)
        if preds.sum() > 0:
            preds = preds / preds.sum()

        idx = int(np.argmax(preds))
        code = self.class_codes[idx] if idx < len(self.class_codes) else "c0"
        label = STATE_FARM_CLASSES.get(code, code)
        conf = float(preds[idx])
        prob_dict = {
            STATE_FARM_CLASSES.get(self.class_codes[i], self.class_codes[i]): round(float(preds[i]), 4)
            for i in range(min(len(self.class_codes), len(preds)))
        }
        return DistractionPrediction(
            available=True,
            class_code=code,
            class_label=label,
            confidence=round(conf, 4),
            probabilities=preds,
            probabilities_dict=prob_dict,
            latency_ms=round(latency_ms, 2),
        )
