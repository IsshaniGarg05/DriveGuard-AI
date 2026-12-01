"""Unit tests for dataset validation, preprocessing, model loading, and prediction."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from config import EYE_STATE_MODEL_PATH, YAWNING_MODEL_PATH
from src.distraction_detector import DistractionDetector
from src.drowsiness_detector import DrowsinessDetector
from training.dataset_manager import is_valid_image, validate_and_deduplicate_records


def test_corrupted_image_and_deduplication(tmp_path: Path) -> None:
    valid_path = tmp_path / "valid.png"
    dup_path = tmp_path / "dup.png"
    corrupt_path = tmp_path / "corrupt.png"

    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(valid_path), img)
    cv2.imwrite(str(dup_path), img)
    corrupt_path.write_bytes(b"not-a-valid-image-header")

    assert is_valid_image(valid_path)
    assert not is_valid_image(corrupt_path)

    records = [
        {"filepath": str(valid_path), "label_idx": 0},
        {"filepath": str(dup_path), "label_idx": 0},
        {"filepath": str(corrupt_path), "label_idx": 1},
    ]
    clean, stats = validate_and_deduplicate_records(records, deduplicate=True)
    assert stats["corrupted"] == 1
    assert stats["duplicates_removed"] == 1
    assert stats["valid"] == 1
    assert len(clean) == 1


def test_missing_model_graceful_handling(tmp_path: Path) -> None:
    dist_det = DistractionDetector(model_path=tmp_path / "missing_dist.keras")
    assert not dist_det.is_available
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    pred = dist_det.predict(frame)
    assert not pred.available
    assert pred.class_code == "c0"
    assert pred.error_message is not None

    drow_det = DrowsinessDetector(
        eye_model_path=tmp_path / "missing_eye.keras",
        yawn_model_path=tmp_path / "missing_yawn.keras",
    )
    eye_prob, _ = drow_det.predict_eye_closed_prob(frame, frame)
    yawn_prob, _ = drow_det.predict_yawn_prob(frame)
    assert eye_prob is None
    assert yawn_prob is None


def test_preprocessing_shapes() -> None:
    frame = np.full((300, 400, 3), 255, dtype=np.uint8)
    batch = DistractionDetector.preprocess_frame(frame)
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32
    assert float(batch.max()) <= 1.0 and float(batch.min()) >= 0.0


def test_saved_eye_and_yawn_models_predict() -> None:
    if not EYE_STATE_MODEL_PATH.exists():
        pytest.skip("eye_state_model.keras not trained yet")

    det = DrowsinessDetector()
    assert det.eye_model is not None
    dummy_eye = np.full((96, 96, 3), 110, dtype=np.uint8)
    eye_prob, latency = det.predict_eye_closed_prob(dummy_eye, dummy_eye)
    assert eye_prob is not None
    assert 0.0 <= eye_prob <= 1.0
    assert latency > 0.0

    if YAWNING_MODEL_PATH.exists():
        assert det.yawn_model is not None
        dummy_face = np.full((240, 320, 3), 120, dtype=np.uint8)
        yawn_prob, y_lat = det.predict_yawn_prob(dummy_face)
        assert yawn_prob is not None
        assert 0.0 <= yawn_prob <= 1.0
        assert y_lat > 0.0
