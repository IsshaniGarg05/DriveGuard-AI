"""Eye-state and yawning CNN inference wrapper with documented geometric fallback."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import (
    EYE_IMG_SIZE,
    EYE_STATE_CLASSES,
    EYE_STATE_MODEL_PATH,
    MODEL_METADATA_PATH,
    YAWNING_CLASSES,
    YAWNING_IMG_SIZE,
    YAWNING_MODEL_PATH,
)
from utils.metrics import load_model_metadata


@dataclass
class DrowsinessCNNSignals:
    """CNN probabilities for eye closure and yawning (None if model unavailable)."""

    eye_model_available: bool
    eye_closed_prob: Optional[float]
    eye_latency_ms: float
    yawn_model_available: bool
    yawn_prob: Optional[float]
    yawn_latency_ms: float
    eye_load_error: Optional[str] = None
    yawn_load_error: Optional[str] = None


class DrowsinessDetector:
    """Loads Eye-State and optional Yawning Keras models once for real-time inference."""

    def __init__(
        self,
        eye_model_path=EYE_STATE_MODEL_PATH,
        yawn_model_path=YAWNING_MODEL_PATH,
    ) -> None:
        self.eye_model_path = eye_model_path
        self.yawn_model_path = yawn_model_path
        self.eye_model = None
        self.yawn_model = None
        self.eye_classes: List[str] = list(EYE_STATE_CLASSES)
        self.yawn_classes: List[str] = list(YAWNING_CLASSES)
        self.eye_load_error: Optional[str] = None
        self.yawn_load_error: Optional[str] = None
        self._load_models()

    def _load_models(self) -> None:
        meta = load_model_metadata(MODEL_METADATA_PATH)
        try:
            import tensorflow as tf
        except Exception as exc:
            self.eye_load_error = f"TensorFlow import error: {exc}"
            self.yawn_load_error = self.eye_load_error
            return

        if self.eye_model_path.exists():
            try:
                self.eye_model = tf.keras.models.load_model(self.eye_model_path, compile=False)
                eye_meta = meta.get("eye_state", {})
                if isinstance(eye_meta.get("class_names"), list):
                    self.eye_classes = eye_meta["class_names"]
            except Exception as exc:
                self.eye_model = None
                self.eye_load_error = f"Failed to load eye-state model: {exc}"
        else:
            self.eye_load_error = (
                f"Eye-state model not found at {self.eye_model_path}; using EAR geometric fallback."
            )

        if self.yawn_model_path.exists():
            try:
                self.yawn_model = tf.keras.models.load_model(self.yawn_model_path, compile=False)
                yawn_meta = meta.get("yawning", {})
                if isinstance(yawn_meta.get("class_names"), list):
                    self.yawn_classes = yawn_meta["class_names"]
            except Exception as exc:
                self.yawn_model = None
                self.yawn_load_error = f"Failed to load yawning model: {exc}"
        else:
            self.yawn_load_error = (
                f"Yawning model not found at {self.yawn_model_path}; using geometric MAR detector."
            )

    @staticmethod
    def _preprocess_crop(bgr_crop: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, target_size, interpolation=cv2.INTER_AREA)
        arr = resized.astype(np.float32) / 255.0
        return np.expand_dims(arr, axis=0)

    def _closed_class_index(self) -> int:
        for idx, name in enumerate(self.eye_classes):
            if "closed" in name.lower():
                return idx
        return 0

    def _yawn_class_index(self) -> int:
        for idx, name in enumerate(self.yawn_classes):
            if "yawn" in name.lower() and "no" not in name.lower() and "not" not in name.lower():
                return idx
        return 1

    def predict_eye_closed_prob(
        self,
        left_eye_crop: Optional[np.ndarray],
        right_eye_crop: Optional[np.ndarray],
    ) -> Tuple[Optional[float], float]:
        """Return average closed-eye probability across visible eye crops."""
        if self.eye_model is None:
            return None, 0.0

        crops = [c for c in (left_eye_crop, right_eye_crop) if c is not None and c.size > 0]
        if not crops:
            return None, 0.0

        t0 = time.perf_counter()
        batch = np.vstack([self._preprocess_crop(c, EYE_IMG_SIZE) for c in crops])
        preds = self.eye_model(batch, training=False).numpy()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        closed_idx = self._closed_class_index()
        if preds.shape[1] == 1:
            # Binary sigmoid: index 1 is positive class
            probs = preds[:, 0] if closed_idx == 1 else (1.0 - preds[:, 0])
        else:
            probs = preds[:, closed_idx]

        return round(float(np.mean(probs)), 4), round(latency_ms, 2)

    def predict_yawn_prob(self, face_or_frame_bgr: Optional[np.ndarray]) -> Tuple[Optional[float], float]:
        """Return yawning probability from a driver face/webcam frame if yawning CNN is trained."""
        if self.yawn_model is None or face_or_frame_bgr is None or face_or_frame_bgr.size == 0:
            return None, 0.0

        t0 = time.perf_counter()
        batch = self._preprocess_crop(face_or_frame_bgr, YAWNING_IMG_SIZE)
        preds = self.yawn_model(batch, training=False).numpy()[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        yawn_idx = self._yawn_class_index()
        if len(preds) == 1:
            prob = float(preds[0]) if yawn_idx == 1 else float(1.0 - preds[0])
        else:
            prob = float(preds[yawn_idx])
        return round(prob, 4), round(latency_ms, 2)

    def predict(
        self,
        left_eye_crop: Optional[np.ndarray],
        right_eye_crop: Optional[np.ndarray],
        mouth_crop: Optional[np.ndarray] = None,
        run_eye: bool = True,
        run_yawn: bool = True,
    ) -> DrowsinessCNNSignals:
        eye_prob, eye_ms = (
            self.predict_eye_closed_prob(left_eye_crop, right_eye_crop) if run_eye else (None, 0.0)
        )
        yawn_prob, yawn_ms = (
            self.predict_yawn_prob(mouth_crop) if run_yawn else (None, 0.0)
        )
        return DrowsinessCNNSignals(
            eye_model_available=self.eye_model is not None,
            eye_closed_prob=eye_prob,
            eye_latency_ms=eye_ms,
            yawn_model_available=self.yawn_model is not None,
            yawn_prob=yawn_prob,
            yawn_latency_ms=yawn_ms,
            eye_load_error=self.eye_load_error,
            yawn_load_error=self.yawn_load_error,
        )
