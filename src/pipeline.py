"""Unified end-to-end inference pipeline shared by Live Webcam and Video Upload modes."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from config import DriveGuardSettings
from src.alert_manager import AlertManager, AlertRecord
from src.distraction_detector import DistractionDetector, DistractionPrediction
from src.drowsiness_detector import DrowsinessDetector
from src.feature_engineering import GeometricFeatures, crop_roi, extract_geometric_features
from src.landmark_extractor import LandmarkExtractionResult, LandmarkExtractor
from src.risk_engine import RiskAssessment, RiskEngine
from src.temporal_analyzer import TemporalAnalyzer, TemporalState


@dataclass
class FrameAnalysisResult:
    """Complete output of processing a single BGR video frame."""

    annotated_frame: np.ndarray
    landmarks: LandmarkExtractionResult
    geom: Optional[GeometricFeatures]
    temporal: TemporalState
    risk: RiskAssessment
    alert: Optional[AlertRecord]
    distraction_pred: Optional[DistractionPrediction]
    total_latency_ms: float
    measured_fps: float


class DriveGuardPipeline:
    """Orchestrates CV landmarks, CNN models, temporal analysis, risk scoring, and alerts."""

    def __init__(
        self,
        settings: DriveGuardSettings,
        enable_audio_thread: bool = True,
    ) -> None:
        self.settings = settings
        self.landmark_extractor = LandmarkExtractor()
        self.distraction_detector = DistractionDetector()
        self.drowsiness_detector = DrowsinessDetector()
        self.temporal_analyzer = TemporalAnalyzer(settings)
        self.risk_engine = RiskEngine(settings)
        self.alert_manager = AlertManager(settings, enable_audio_thread=enable_audio_thread)

        self._frame_idx: int = 0
        self._last_distraction_pred: Optional[DistractionPrediction] = None
        self._last_eye_prob: Optional[float] = None
        self._last_yawn_prob: Optional[float] = None
        self._last_ts: Optional[float] = None
        self._fps_ema: float = 0.0

    def update_settings(self, settings: DriveGuardSettings) -> None:
        self.settings = settings
        self.temporal_analyzer.update_settings(settings)
        self.risk_engine.update_settings(settings)
        self.alert_manager.update_settings(settings)

    def reset_state(self) -> None:
        self._frame_idx = 0
        self._last_distraction_pred = None
        self._last_eye_prob = None
        self._last_yawn_prob = None
        self._last_ts = None
        self._fps_ema = 0.0
        self.temporal_analyzer.reset()

    def process_frame(
        self,
        bgr_frame: np.ndarray,
        timestamp_sec: Optional[float] = None,
        draw_overlay: bool = True,
    ) -> FrameAnalysisResult:
        """Process one BGR frame through landmarks, CNNs, temporal analyzer, and risk engine."""
        t_start = time.perf_counter()
        now = time.monotonic() if timestamp_sec is None else float(timestamp_sec)
        self._frame_idx += 1

        if self._last_ts is not None and now > self._last_ts:
            inst_fps = 1.0 / (now - self._last_ts)
            self._fps_ema = inst_fps if self._fps_ema == 0 else 0.85 * self._fps_ema + 0.15 * inst_fps
        self._last_ts = now

        # 1. Face & 478 facial landmarks
        lm_res = self.landmark_extractor.extract(bgr_frame)
        geom: Optional[GeometricFeatures] = None

        eye_prob: Optional[float] = self._last_eye_prob
        yawn_prob: Optional[float] = self._last_yawn_prob

        if lm_res.face_detected and lm_res.landmarks_px is not None:
            geom = extract_geometric_features(lm_res.landmarks_px, bgr_frame.shape)

            # Eye-state CNN (strided for CPU efficiency)
            if self.drowsiness_detector.eye_model is not None and (
                self._frame_idx % max(1, self.settings.eye_frame_stride) == 0
                or self._last_eye_prob is None
            ):
                l_crop = crop_roi(bgr_frame, geom.left_eye_bbox)
                r_crop = crop_roi(bgr_frame, geom.right_eye_bbox)
                eye_prob, _ = self.drowsiness_detector.predict_eye_closed_prob(l_crop, r_crop)
                self._last_eye_prob = eye_prob

            # Yawning CNN on the mouth ROI (if available), with MAR as the fallback
            if self.drowsiness_detector.yawn_model is not None and (
                self._frame_idx % max(1, self.settings.yawn_frame_stride) == 0
                or self._last_yawn_prob is None
            ):
                mouth_crop = crop_roi(bgr_frame, geom.mouth_bbox)
                yawn_prob, _ = self.drowsiness_detector.predict_yawn_prob(mouth_crop)
                self._last_yawn_prob = yawn_prob
        else:
            self._last_eye_prob = None
            eye_prob = None

        # 2. Upper-body Distraction CNN (never face-only crop!)
        if self.distraction_detector.is_available and (
            self._frame_idx % max(1, self.settings.distraction_frame_stride) == 0
            or self._last_distraction_pred is None
        ):
            self._last_distraction_pred = self.distraction_detector.predict(bgr_frame)

        dist_vec = (
            self._last_distraction_pred.probabilities
            if self._last_distraction_pred is not None and self._last_distraction_pred.available
            else None
        )

        # 3. Temporal aggregation & Risk Engine
        temporal = self.temporal_analyzer.update(
            timestamp=now,
            face_detected=lm_res.face_detected,
            geom=geom,
            eye_cnn_closed_prob=eye_prob,
            yawn_cnn_prob=yawn_prob,
            distraction_probs_vec=dist_vec,
        )
        risk = self.risk_engine.evaluate(temporal)
        alert = self.alert_manager.maybe_trigger(risk, now_ts=now)

        # 4. Annotated HUD overlay
        if draw_overlay:
            annotated = self.landmark_extractor.draw_overlays(bgr_frame, lm_res, risk_level=risk.risk_level)
            annotated = self._draw_hud(annotated, geom, temporal, risk)
        else:
            annotated = bgr_frame

        total_ms = (time.perf_counter() - t_start) * 1000.0
        eff_fps = self._fps_ema if self._fps_ema > 0 else (1000.0 / max(total_ms, 1.0))

        return FrameAnalysisResult(
            annotated_frame=annotated,
            landmarks=lm_res,
            geom=geom,
            temporal=temporal,
            risk=risk,
            alert=alert,
            distraction_pred=self._last_distraction_pred,
            total_latency_ms=round(total_ms, 2),
            measured_fps=round(eff_fps, 1),
        )

    @staticmethod
    def _draw_hud(
        frame: np.ndarray,
        geom: Optional[GeometricFeatures],
        temporal: TemporalState,
        risk: RiskAssessment,
    ) -> np.ndarray:
        """Render clean automotive telemetry HUD bar on top of the frame."""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 58), (15, 23, 42), -1)
        frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)

        badge_colors = {
            "LOW": (16, 185, 129),
            "MEDIUM": (0, 191, 255),
            "HIGH": (0, 128, 255),
            "CRITICAL": (68, 68, 239),
        }
        col = badge_colors.get(risk.risk_level, (212, 182, 6))

        cv2.putText(
            frame,
            f"STATUS: {risk.driver_status.upper()} | RISK: {risk.risk_level} ({risk.risk_score:.0f}/100)",
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            col,
            2,
            cv2.LINE_AA,
        )

        if geom is not None:
            hud2 = (
                f"EAR:{geom.avg_ear:.2f} MAR:{geom.mar:.2f} "
                f"PERCLOS:{temporal.perclos*100:.0f}% "
                f"Yaw:{geom.head_yaw:+.0f} Pitch:{geom.head_pitch:+.0f} Gaze:{geom.gaze_direction}"
            )
        else:
            hud2 = f"Activity: {temporal.distraction_label} | Face not visible ({temporal.missing_face_duration_sec:.1f}s)"

        cv2.putText(
            frame,
            hud2,
            (12, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )
        return frame

    def close(self) -> None:
        self.alert_manager.shutdown()
        self.landmark_extractor.close()
