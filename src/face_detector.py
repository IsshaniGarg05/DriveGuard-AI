"""Driver face bounding-box detection using MediaPipe landmarks or OpenCV Haar fallback."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


class FaceDetector:
    """Provides face bounding-box extraction from landmarks or OpenCV Haar Cascade."""

    def __init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._haar = cv2.CascadeClassifier(cascade_path)

    @staticmethod
    def bbox_from_landmarks(
        landmarks_px: np.ndarray,
        frame_shape: Tuple[int, int, int],
        pad_ratio: float = 0.08,
    ) -> Tuple[int, int, int, int]:
        """Compute tight padded face bounding box (x1, y1, x2, y2) from 2D landmarks."""
        h, w = frame_shape[:2]
        xs = landmarks_px[:, 0]
        ys = landmarks_px[:, 1]
        x1, x2 = float(xs.min()), float(xs.max())
        y1, y2 = float(ys.min()), float(ys.max())
        bw = x2 - x1
        bh = y2 - y1
        px1 = max(0, int(x1 - bw * pad_ratio))
        py1 = max(0, int(y1 - bh * pad_ratio))
        px2 = min(w, int(x2 + bw * pad_ratio))
        py2 = min(h, int(y2 + bh * pad_ratio))
        return (px1, py1, px2, py2)

    def detect_haar(self, bgr_frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Fallback face detector if MediaPipe landmarker asset is unavailable."""
        if self._haar.empty():
            return None
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60))
        if len(faces) == 0:
            return None
        # Return largest detected face
        x, y, fw, fh = max(faces, key=lambda box: box[2] * box[3])
        return (int(x), int(y), int(x + fw), int(y + fh))
