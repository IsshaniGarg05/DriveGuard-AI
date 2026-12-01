"""MediaPipe FaceLandmarker wrapper (478 facial & iris landmarks) with overlay rendering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from config import FACE_LANDMARKER_TASK_PATH
from src.face_detector import FaceDetector
from src.feature_engineering import LEFT_EYE_IDX, LEFT_IRIS_IDX, MOUTH_ALL_IDX, RIGHT_EYE_IDX, RIGHT_IRIS_IDX


@dataclass
class LandmarkExtractionResult:
    """Per-frame face detection & 478-point landmark result."""

    face_detected: bool
    landmarks_px: Optional[np.ndarray]
    face_bbox: Optional[Tuple[int, int, int, int]]
    status_message: str


class LandmarkExtractor:
    """Extracts 478 3D facial landmarks using MediaPipe Tasks FaceLandmarker."""

    def __init__(self, model_path: Path = FACE_LANDMARKER_TASK_PATH) -> None:
        self.model_path = model_path
        self.landmarker: Optional[vision.FaceLandmarker] = None
        self.face_detector = FaceDetector()
        self.load_error: Optional[str] = None
        self._init_landmarker()

    def _init_landmarker(self) -> None:
        if not self.model_path.exists():
            self.load_error = (
                f"MediaPipe FaceLandmarker model missing at {self.model_path}. "
                "Download face_landmarker.task to enable landmark extraction."
            )
            return
        try:
            # Read bytes to avoid Windows path encoding issues in C++ base_options
            model_bytes = self.model_path.read_bytes()
            base_options = mp_python.BaseOptions(model_asset_buffer=model_bytes)
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self.landmarker = vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:
            self.landmarker = None
            self.load_error = f"Failed to initialize MediaPipe FaceLandmarker: {exc}"

    @property
    def is_available(self) -> bool:
        return self.landmarker is not None

    def extract(self, bgr_frame: np.ndarray) -> LandmarkExtractionResult:
        """Detect face and extract (N, 3) pixel-space landmarks from a BGR frame."""
        if bgr_frame is None or bgr_frame.size == 0:
            return LandmarkExtractionResult(False, None, None, "Empty frame received")

        if self.landmarker is None:
            bbox = self.face_detector.detect_haar(bgr_frame)
            return LandmarkExtractionResult(
                face_detected=bbox is not None,
                landmarks_px=None,
                face_bbox=bbox,
                status_message=self.load_error or "Landmarker unavailable (Haar bbox only)",
            )

        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        try:
            result = self.landmarker.detect(mp_image)
        except Exception as exc:
            return LandmarkExtractionResult(False, None, None, f"Landmark inference error: {exc}")

        if not result.face_landmarks:
            return LandmarkExtractionResult(False, None, None, "No face detected in frame")

        face_lms = result.face_landmarks[0]
        coords = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in face_lms], dtype=np.float32)
        bbox = FaceDetector.bbox_from_landmarks(coords, bgr_frame.shape)
        return LandmarkExtractionResult(
            face_detected=True,
            landmarks_px=coords,
            face_bbox=bbox,
            status_message="OK",
        )

    @staticmethod
    def draw_overlays(
        frame: np.ndarray,
        result: LandmarkExtractionResult,
        risk_level: str = "LOW",
    ) -> np.ndarray:
        """Draw face bounding box, eye contours, iris centers, and mouth landmarks."""
        annotated = frame.copy()
        color_map = {
            "LOW": (16, 185, 129),      # Emerald (BGR)
            "MEDIUM": (0, 191, 255),    # Amber/Gold
            "HIGH": (0, 128, 255),      # Orange
            "CRITICAL": (68, 68, 239),  # Red
        }
        box_color = color_map.get(risk_level, (212, 182, 6))

        if not result.face_detected:
            cv2.putText(
                annotated,
                "STATUS: NO FACE DETECTED",
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 165, 255),
                2,
                cv2.LINE_AA,
            )
            return annotated

        if result.face_bbox is not None:
            x1, y1, x2, y2 = result.face_bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)

        if result.landmarks_px is not None:
            pts = result.landmarks_px[:, :2].astype(int)
            # Draw eye contours
            for eye_idx in (LEFT_EYE_IDX, RIGHT_EYE_IDX):
                poly = pts[eye_idx].reshape((-1, 1, 2))
                cv2.polylines(annotated, [poly], isClosed=True, color=(212, 182, 6), thickness=1)

            # Draw iris points
            if pts.shape[0] >= 478:
                for idx in (LEFT_IRIS_IDX[0], RIGHT_IRIS_IDX[0]):
                    cv2.circle(annotated, tuple(pts[idx]), 2, (255, 255, 0), -1)

            # Draw mouth keypoints
            for idx in MOUTH_ALL_IDX:
                cv2.circle(annotated, tuple(pts[idx]), 2, (180, 120, 255), -1)

        return annotated

    def close(self) -> None:
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:
                pass
            self.landmarker = None
