"""Unit tests for camera capture failure handling and MediaPipe/CV graceful fallbacks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.camera import VideoStream
from src.feature_engineering import compute_ear, compute_mar
from src.landmark_extractor import LandmarkExtractor


def test_video_stream_invalid_file_graceful_error(tmp_path: Path) -> None:
    missing_video = tmp_path / "does_not_exist.mp4"
    stream = VideoStream(source=str(missing_video))
    ok, msg = stream.open()
    assert not ok
    assert "Unable to open video file" in msg
    ok_read, frame = stream.read()
    assert not ok_read
    assert frame is None
    stream.release()


def test_video_stream_invalid_camera_index_graceful_error() -> None:
    stream = VideoStream(source=99)
    ok, msg = stream.open()
    assert not ok
    assert "Unable to open webcam" in msg
    stream.release()


def test_landmark_extractor_missing_task_file_graceful(tmp_path: Path) -> None:
    extractor = LandmarkExtractor(model_path=tmp_path / "missing.task")
    assert not extractor.is_available
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    res = extractor.extract(blank)
    assert not res.face_detected
    assert res.landmarks_px is None


def test_compute_ear_and_mar_geometry() -> None:
    # Wide open eye polygon: height=10, width=20 -> EAR = (10+10)/(2*20) = 0.5
    open_eye = np.array(
        [[0, 5], [7, 10], [13, 10], [20, 5], [13, 0], [7, 0]],
        dtype=np.float32,
    )
    assert abs(compute_ear(open_eye) - 0.5) < 1e-4

    # Closed eye polygon: height=1, width=20 -> EAR = 0.05
    closed_eye = np.array(
        [[0, 5], [7, 5.5], [13, 5.5], [20, 5], [13, 4.5], [7, 4.5]],
        dtype=np.float32,
    )
    assert compute_ear(closed_eye) < 0.10

    # Synthetic 478 landmarks for MAR check
    lms = np.zeros((478, 2), dtype=np.float32)
    lms[61] = [0, 0]
    lms[291] = [100, 0]
    for a, b in ((13, 14), (82, 87), (312, 317)):
        lms[a] = [50, -35]
        lms[b] = [50, 35]
    mar = compute_mar(lms)
    assert abs(mar - 0.7) < 1e-4
