"""Temporal behavior analyzer for drowsiness, blink filtering, PERCLOS, and distraction persistence."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from config import DriveGuardSettings, STATE_FARM_CLASSES, STATE_FARM_CLASS_CODES
from src.feature_engineering import GeometricFeatures


@dataclass
class TemporalState:
    """Aggregated temporal indicators at timestamp t."""

    timestamp: float
    face_detected: bool
    is_eye_closed: bool
    eye_closed_prob: float
    eye_closure_duration_sec: float
    prolonged_eye_closure: bool
    total_blinks: int
    long_blinks_in_window: int
    repeated_long_blinks: bool
    blink_rate_per_min: float
    perclos: float
    is_yawning: bool
    yawn_duration_sec: float
    yawn_count_in_window: int
    is_head_nodding: bool
    head_nod_duration_sec: float
    is_looking_away: bool
    looking_away_duration_sec: float
    drowsiness_score: float
    drowsy_state: bool
    distraction_code: str
    distraction_label: str
    distraction_confidence: float
    distraction_probs: Dict[str, float]
    distraction_duration_sec: float
    persistent_distraction: bool
    missing_face_duration_sec: float
    no_yawn_or_eye_sources: List[str] = field(default_factory=list)


class TemporalAnalyzer:
    """Maintains rolling-window state and hysteresis for driver behavior."""

    def __init__(self, settings: DriveGuardSettings) -> None:
        self.settings = settings
        self.reset()

    def update_settings(self, settings: DriveGuardSettings) -> None:
        self.settings = settings

    def reset(self) -> None:
        self._eye_samples: Deque[Tuple[float, bool]] = deque()
        self._blink_timestamps: Deque[float] = deque()
        self._long_blink_timestamps: Deque[float] = deque()
        self._yawn_timestamps: Deque[float] = deque()

        self._eye_closed_since: Optional[float] = None
        self._yawn_since: Optional[float] = None
        self._yawn_counted_current: bool = False
        self._head_nod_since: Optional[float] = None
        self._looking_away_since: Optional[float] = None
        self._distraction_since: Optional[float] = None
        self._active_distraction_code: str = "c0"
        self._missing_face_since: Optional[float] = None

        self._total_blinks: int = 0
        self._ema_eye_closed_prob: float = 0.0
        self._ema_distraction_probs: Optional[np.ndarray] = None
        self._drowsy_hysteresis_active: bool = False

    def _prune_deque(self, dq: Deque, cutoff: float, pair: bool = False) -> None:
        while dq:
            ts = dq[0][0] if pair else dq[0]
            if ts < cutoff:
                dq.popleft()
            else:
                break

    def update(
        self,
        timestamp: float,
        face_detected: bool,
        geom: Optional[GeometricFeatures],
        eye_cnn_closed_prob: Optional[float] = None,
        yawn_cnn_prob: Optional[float] = None,
        distraction_probs_vec: Optional[np.ndarray] = None,
    ) -> TemporalState:
        """Process one frame's measurements and return temporally smoothed state."""
        s = self.settings
        sources_used: List[str] = []

        # ------------------------------------------------------------------
        # 1. Distraction probabilities (upper-body CNN, EMA smoothed)
        # ------------------------------------------------------------------
        if distraction_probs_vec is not None and len(distraction_probs_vec) == len(STATE_FARM_CLASS_CODES):
            vec = np.asarray(distraction_probs_vec, dtype=float)
            if self._ema_distraction_probs is None:
                self._ema_distraction_probs = vec.copy()
            else:
                self._ema_distraction_probs = (
                    s.ema_alpha * vec + (1.0 - s.ema_alpha) * self._ema_distraction_probs
                )
        elif self._ema_distraction_probs is None:
            # Default neutral prior until model produces first prediction
            self._ema_distraction_probs = np.zeros(len(STATE_FARM_CLASS_CODES), dtype=float)
            self._ema_distraction_probs[0] = 1.0

        smoothed_dist = self._ema_distraction_probs
        best_idx = int(np.argmax(smoothed_dist))
        best_code = STATE_FARM_CLASS_CODES[best_idx]
        best_conf = float(smoothed_dist[best_idx])

        # Require minimum confidence before accusing driver of distraction
        if best_code != "c0" and best_conf < s.distraction_conf_threshold:
            effective_code = "c0"
            effective_conf = float(smoothed_dist[0])
        else:
            effective_code = best_code
            effective_conf = best_conf

        if effective_code != "c0":
            if self._distraction_since is None or self._active_distraction_code != effective_code:
                self._distraction_since = timestamp
                self._active_distraction_code = effective_code
            distraction_duration = timestamp - self._distraction_since
        else:
            self._distraction_since = None
            self._active_distraction_code = "c0"
            distraction_duration = 0.0

        persistent_distraction = (
            effective_code != "c0" and distraction_duration >= s.distraction_persistence_sec
        )

        dist_dict = {
            STATE_FARM_CLASSES[code]: round(float(smoothed_dist[i]), 4)
            for i, code in enumerate(STATE_FARM_CLASS_CODES)
        }

        # ------------------------------------------------------------------
        # 2. Face & Eye-State / Drowsiness Temporal Analysis
        # ------------------------------------------------------------------
        if not face_detected or geom is None:
            if self._missing_face_since is None:
                self._missing_face_since = timestamp
            missing_dur = timestamp - self._missing_face_since

            # Reset transient eye/mouth timers if face lost for > 1s
            if missing_dur > 1.0:
                self._eye_closed_since = None
                self._yawn_since = None
                self._head_nod_since = None
                self._looking_away_since = None

            self._prune_deque(self._eye_samples, timestamp - s.perclos_window_sec, pair=True)
            self._prune_deque(self._blink_timestamps, timestamp - 60.0)
            self._prune_deque(self._long_blink_timestamps, timestamp - s.perclos_window_sec)
            self._prune_deque(self._yawn_timestamps, timestamp - 60.0)

            perclos = (
                sum(1 for _, closed in self._eye_samples if closed) / len(self._eye_samples)
                if self._eye_samples
                else 0.0
            )
            return TemporalState(
                timestamp=timestamp,
                face_detected=False,
                is_eye_closed=False,
                eye_closed_prob=round(self._ema_eye_closed_prob, 4),
                eye_closure_duration_sec=0.0,
                prolonged_eye_closure=False,
                total_blinks=self._total_blinks,
                long_blinks_in_window=len(self._long_blink_timestamps),
                repeated_long_blinks=len(self._long_blink_timestamps) >= s.long_blink_freq_threshold,
                blink_rate_per_min=float(len(self._blink_timestamps)),
                perclos=round(perclos, 4),
                is_yawning=False,
                yawn_duration_sec=0.0,
                yawn_count_in_window=len(self._yawn_timestamps),
                is_head_nodding=False,
                head_nod_duration_sec=0.0,
                is_looking_away=False,
                looking_away_duration_sec=0.0,
                drowsiness_score=round(min(1.0, perclos / max(s.perclos_threshold, 1e-3) * 0.5), 4),
                drowsy_state=self._drowsy_hysteresis_active,
                distraction_code=effective_code,
                distraction_label=STATE_FARM_CLASSES[effective_code],
                distraction_confidence=round(effective_conf, 4),
                distraction_probs=dist_dict,
                distraction_duration_sec=round(distraction_duration, 2),
                persistent_distraction=persistent_distraction,
                missing_face_duration_sec=round(missing_dur, 2),
                no_yawn_or_eye_sources=sources_used,
            )

        self._missing_face_since = None

        # Fuse geometric EAR closure signal with Eye-State CNN probability
        ear_closed_score = float(np.clip((s.ear_threshold - geom.avg_ear) / 0.10 + 0.5, 0.0, 1.0))
        if eye_cnn_closed_prob is not None:
            raw_closed_prob = (
                s.eye_cnn_weight * float(eye_cnn_closed_prob)
                + s.ear_weight * ear_closed_score
            )
            sources_used.append("EyeCNN+EAR")
        else:
            raw_closed_prob = ear_closed_score
            sources_used.append("EAR-only")

        self._ema_eye_closed_prob = (
            s.ema_alpha * raw_closed_prob + (1.0 - s.ema_alpha) * self._ema_eye_closed_prob
        )
        is_eye_closed = (
            self._ema_eye_closed_prob >= s.eye_closed_prob_threshold
            or geom.avg_ear < s.ear_threshold * 0.85
        )

        # Blink & prolonged closure tracking
        if is_eye_closed:
            if self._eye_closed_since is None:
                self._eye_closed_since = timestamp
            eye_closure_dur = timestamp - self._eye_closed_since
        else:
            if self._eye_closed_since is not None:
                closed_dur = timestamp - self._eye_closed_since
                if 0.06 <= closed_dur <= s.normal_blink_max_sec:
                    self._total_blinks += 1
                    self._blink_timestamps.append(timestamp)
                elif closed_dur >= s.long_blink_min_sec:
                    self._total_blinks += 1
                    self._blink_timestamps.append(timestamp)
                    self._long_blink_timestamps.append(timestamp)
                self._eye_closed_since = None
            eye_closure_dur = 0.0

        self._eye_samples.append((timestamp, is_eye_closed))
        self._prune_deque(self._eye_samples, timestamp - s.perclos_window_sec, pair=True)
        self._prune_deque(self._blink_timestamps, timestamp - 60.0)
        self._prune_deque(self._long_blink_timestamps, timestamp - s.perclos_window_sec)

        perclos = sum(1 for _, c in self._eye_samples if c) / max(len(self._eye_samples), 1)
        prolonged_eye_closure = eye_closure_dur >= s.prolonged_eye_closure_sec
        long_blinks_in_window = len(self._long_blink_timestamps)
        repeated_long_blinks = long_blinks_in_window >= s.long_blink_freq_threshold

        # Yawning tracking (CNN + MAR fusion or MAR geometric fallback)
        if yawn_cnn_prob is not None:
            yawn_frame = (yawn_cnn_prob >= s.yawn_prob_threshold) or (geom.mar >= s.mar_threshold)
            sources_used.append("YawnCNN+MAR")
        else:
            yawn_frame = geom.mar >= s.mar_threshold
            sources_used.append("MAR-geometric")

        if yawn_frame:
            if self._yawn_since is None:
                self._yawn_since = timestamp
                self._yawn_counted_current = False
            yawn_dur = timestamp - self._yawn_since
            if yawn_dur >= s.yawn_min_duration_sec and not self._yawn_counted_current:
                self._yawn_timestamps.append(timestamp)
                self._yawn_counted_current = True
        else:
            self._yawn_since = None
            self._yawn_counted_current = False
            yawn_dur = 0.0

        self._prune_deque(self._yawn_timestamps, timestamp - 60.0)
        is_yawning = yawn_dur >= s.yawn_min_duration_sec

        # Head nodding (downward pitch)
        if geom.head_pitch >= s.head_pitch_nod_deg:
            if self._head_nod_since is None:
                self._head_nod_since = timestamp
            nod_dur = timestamp - self._head_nod_since
        else:
            self._head_nod_since = None
            nod_dur = 0.0
        is_head_nodding = nod_dur >= s.head_nod_min_duration_sec

        # Looking away (head yaw/pitch or iris gaze offset)
        looking_away_frame = (
            abs(geom.head_yaw) >= s.head_yaw_away_deg
            or abs(geom.head_pitch) >= s.head_pitch_away_deg
            or abs(geom.gaze_offset_x) >= s.gaze_away_offset
        )
        if looking_away_frame:
            if self._looking_away_since is None:
                self._looking_away_since = timestamp
            looking_away_dur = timestamp - self._looking_away_since
        else:
            self._looking_away_since = None
            looking_away_dur = 0.0
        is_looking_away = looking_away_dur >= s.looking_away_min_sec

        # Composite rolling drowsiness score in [0, 1]
        perclos_factor = min(1.0, perclos / max(s.perclos_threshold, 1e-3))
        closure_factor = min(1.0, eye_closure_dur / max(s.prolonged_eye_closure_sec, 1e-3))
        yawn_factor = 1.0 if is_yawning else min(0.6, len(self._yawn_timestamps) * 0.25)
        nod_factor = 1.0 if is_head_nodding else 0.0
        long_blink_factor = min(1.0, long_blinks_in_window / max(s.long_blink_freq_threshold, 1))

        drowsiness_score = float(
            np.clip(
                0.35 * closure_factor
                + 0.25 * perclos_factor
                + 0.15 * long_blink_factor
                + 0.15 * yawn_factor
                + 0.10 * nod_factor,
                0.0,
                1.0,
            )
        )

        # Hysteresis: enter drowsy >= 0.55 or prolonged closure; exit only below 0.35
        if prolonged_eye_closure or drowsiness_score >= 0.55 or (repeated_long_blinks and perclos >= s.perclos_threshold * 0.8):
            self._drowsy_hysteresis_active = True
        elif drowsiness_score < 0.35 and not is_eye_closed and not is_yawning:
            self._drowsy_hysteresis_active = False

        return TemporalState(
            timestamp=timestamp,
            face_detected=True,
            is_eye_closed=is_eye_closed,
            eye_closed_prob=round(self._ema_eye_closed_prob, 4),
            eye_closure_duration_sec=round(eye_closure_dur, 2),
            prolonged_eye_closure=prolonged_eye_closure,
            total_blinks=self._total_blinks,
            long_blinks_in_window=long_blinks_in_window,
            repeated_long_blinks=repeated_long_blinks,
            blink_rate_per_min=float(len(self._blink_timestamps)),
            perclos=round(perclos, 4),
            is_yawning=is_yawning,
            yawn_duration_sec=round(yawn_dur, 2),
            yawn_count_in_window=len(self._yawn_timestamps),
            is_head_nodding=is_head_nodding,
            head_nod_duration_sec=round(nod_dur, 2),
            is_looking_away=is_looking_away,
            looking_away_duration_sec=round(looking_away_dur, 2),
            drowsiness_score=round(drowsiness_score, 4),
            drowsy_state=self._drowsy_hysteresis_active,
            distraction_code=effective_code,
            distraction_label=STATE_FARM_CLASSES[effective_code],
            distraction_confidence=round(effective_conf, 4),
            distraction_probs=dist_dict,
            distraction_duration_sec=round(distraction_duration, 2),
            persistent_distraction=persistent_distraction,
            missing_face_duration_sec=0.0,
            no_yawn_or_eye_sources=sources_used,
        )
