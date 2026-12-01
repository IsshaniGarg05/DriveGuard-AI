"""Camera and video capture abstraction with graceful error handling."""

from __future__ import annotations

import time
from typing import Optional, Tuple

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when camera or video source cannot be opened or read."""


class VideoStream:
    """Unified wrapper around OpenCV webcam or video file capture."""

    def __init__(
        self,
        source: int | str = 0,
        width: int = 640,
        height: int = 480,
        mirror: bool = False,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.mirror = mirror
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_webcam = isinstance(source, int)
        self._last_frame_time: Optional[float] = None
        self.measured_fps: float = 0.0

    def open(self) -> Tuple[bool, str]:
        """Open the capture device or video file safely."""
        if self.cap is not None and self.cap.isOpened():
            return True, "Capture already open."

        try:
            if self.is_webcam:
                # Prefer DirectShow on Windows for faster webcam initialization
                self.cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
                if not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(self.source)
            else:
                self.cap = cv2.VideoCapture(str(self.source))
        except Exception as exc:
            self.cap = None
            return False, f"Failed to initialize capture source ({self.source}): {exc}"

        if self.cap is None or not self.cap.isOpened():
            self.cap = None
            if self.is_webcam:
                return (
                    False,
                    f"Unable to open webcam index {self.source}. "
                    "Check camera permissions, close other apps using the webcam, "
                    "or adjust Camera Index in Settings.",
                )
            return False, f"Unable to open video file: {self.source}"

        if self.is_webcam:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        return True, "Capture opened successfully."

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a single BGR frame and update measured FPS."""
        if self.cap is None or not self.cap.isOpened():
            return False, None

        ok, frame = self.cap.read()
        if not ok or frame is None:
            return False, None

        if self.mirror and self.is_webcam:
            frame = cv2.flip(frame, 1)

        now = time.perf_counter()
        if self._last_frame_time is not None:
            dt = now - self._last_frame_time
            if dt > 0:
                inst_fps = 1.0 / dt
                self.measured_fps = (
                    inst_fps if self.measured_fps == 0 else 0.85 * self.measured_fps + 0.15 * inst_fps
                )
        self._last_frame_time = now
        return True, frame

    @property
    def total_frames(self) -> int:
        if self.cap is None or self.is_webcam:
            return 0
        return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    @property
    def source_fps(self) -> float:
        if self.cap is None:
            return 0.0
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        return fps if fps > 0 else 24.0

    def release(self) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    def __enter__(self) -> "VideoStream":
        ok, msg = self.open()
        if not ok:
            raise CameraError(msg)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


def probe_available_cameras(max_index: int = 3) -> list[int]:
    """Probe camera indices to report available local webcams."""
    available: list[int] = []
    for idx in range(max_index + 1):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap is not None and cap.isOpened():
            ok, _ = cap.read()
            if ok:
                available.append(idx)
            cap.release()
        else:
            if cap is not None:
                cap.release()
    return available
