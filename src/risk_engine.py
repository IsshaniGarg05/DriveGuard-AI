"""Interpretable calibrated risk engine combining temporal drowsiness and distraction signals."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from config import (
    DriveGuardSettings,
    MODERATE_DISTRACTION_CODES,
    PHONE_DISTRACTION_CODES,
    SEVERE_DISTRACTION_CODES,
)
from src.temporal_analyzer import TemporalState


@dataclass
class RiskAssessment:
    """Structured risk evaluation output for dashboard, alerting, and logging."""

    risk_score: float  # 0 to 100
    risk_level: str    # LOW, MEDIUM, HIGH, CRITICAL
    driver_status: str # Awake, Drowsy, Distracted, Critical, No Face
    alert_category: str  # none, drowsiness, phone, distraction, critical
    reasons: List[str] = field(default_factory=list)


class RiskEngine:
    """Rule-calibrated risk scoring over temporal behavioral indicators.

    Design rationale:
    Rather than summing unrelated neural network probabilities (which causes false
    alarms during transient frames), this engine assigns interpretable risk points
    only when temporal persistence and multi-modal evidence corroborate an unsafe
    condition. Severe multi-factor combinations escalate directly to CRITICAL.
    """

    def __init__(self, settings: DriveGuardSettings) -> None:
        self.settings = settings

    def update_settings(self, settings: DriveGuardSettings) -> None:
        self.settings = settings

    def evaluate(self, state: TemporalState) -> RiskAssessment:
        s = self.settings
        score = 0.0
        reasons: List[str] = []
        severe_flags = 0

        # 1. Drowsiness indicators
        if state.prolonged_eye_closure:
            score += 52.0
            severe_flags += 1
            reasons.append(
                f"Prolonged eye closure ({state.eye_closure_duration_sec:.1f}s >= {s.prolonged_eye_closure_sec:.1f}s)"
            )
        elif state.is_eye_closed and state.eye_closure_duration_sec >= s.long_blink_min_sec:
            score += 20.0
            reasons.append(f"Extended blink ({state.eye_closure_duration_sec:.1f}s)")

        if state.perclos >= s.perclos_threshold:
            score += 26.0
            severe_flags += 1
            reasons.append(
                f"Elevated PERCLOS ({state.perclos * 100:.0f}% >= {s.perclos_threshold * 100:.0f}%)"
            )

        if state.repeated_long_blinks:
            score += 18.0
            reasons.append(
                f"Frequent long blinks ({state.long_blinks_in_window} in {s.perclos_window_sec:.0f}s)"
            )

        if state.is_yawning:
            score += 18.0
            reasons.append(f"Yawning detected ({state.yawn_duration_sec:.1f}s)")
        elif state.yawn_count_in_window >= 2:
            score += 12.0
            reasons.append(f"Repeated yawning ({state.yawn_count_in_window}/min)")

        if state.is_head_nodding:
            score += 26.0
            severe_flags += 1
            reasons.append(f"Head nodding detected ({state.head_nod_duration_sec:.1f}s)")

        # 2. Upper-body distraction indicators (State Farm CNN)
        code = state.distraction_code
        if code != "c0":
            if state.persistent_distraction:
                if code in PHONE_DISTRACTION_CODES:
                    score += 50.0
                    severe_flags += 1
                    reasons.append(
                        f"Persistent phone activity: {state.distraction_label} "
                        f"({state.distraction_confidence * 100:.0f}%, {state.distraction_duration_sec:.1f}s)"
                    )
                elif code in SEVERE_DISTRACTION_CODES:
                    score += 44.0
                    severe_flags += 1
                    reasons.append(
                        f"Persistent high-risk distraction: {state.distraction_label} "
                        f"({state.distraction_duration_sec:.1f}s)"
                    )
                elif code in MODERATE_DISTRACTION_CODES:
                    score += 30.0
                    reasons.append(
                        f"Persistent distraction: {state.distraction_label} "
                        f"({state.distraction_duration_sec:.1f}s)"
                    )
            else:
                score += 12.0
                reasons.append(
                    f"Brief {state.distraction_label} ({state.distraction_duration_sec:.1f}s)"
                )

        # 3. Head pose & iris gaze sustained looking away
        if state.is_looking_away:
            score += 34.0
            severe_flags += 1
            reasons.append(
                f"Sustained looking away from road ({state.looking_away_duration_sec:.1f}s)"
            )

        # 4. Face visibility loss
        if not state.face_detected and state.missing_face_duration_sec >= 2.0:
            score += 22.0
            reasons.append(
                f"Driver face not visible ({state.missing_face_duration_sec:.1f}s)"
            )

        score = float(min(100.0, max(0.0, score)))

        # Multi-indicator escalation rule
        if severe_flags >= 2 or (state.prolonged_eye_closure and state.eye_closure_duration_sec >= 2.5):
            score = max(score, s.risk_high_max + 5.0)

        if score <= s.risk_low_max:
            risk_level = "LOW"
        elif score <= s.risk_medium_max:
            risk_level = "MEDIUM"
        elif score <= s.risk_high_max:
            risk_level = "HIGH"
        else:
            risk_level = "CRITICAL"

        # Primary status & alert category
        is_phone = code in PHONE_DISTRACTION_CODES and state.persistent_distraction
        is_distracted = state.persistent_distraction or state.is_looking_away
        is_drowsy = state.drowsy_state or state.prolonged_eye_closure or state.is_yawning or state.is_head_nodding

        if risk_level == "CRITICAL":
            driver_status = "Critical"
            alert_category = "critical"
        elif not state.face_detected and state.missing_face_duration_sec >= 2.0 and not is_distracted:
            driver_status = "No Face"
            alert_category = "none"
        elif is_drowsy:
            driver_status = "Drowsy"
            alert_category = "drowsiness" if risk_level in ("MEDIUM", "HIGH") else "none"
        elif is_distracted:
            driver_status = "Distracted"
            if risk_level in ("MEDIUM", "HIGH"):
                alert_category = "phone" if is_phone else "distraction"
            else:
                alert_category = "none"
        else:
            driver_status = "Awake"
            alert_category = "none"

        if not reasons:
            reasons.append("Driver appears alert and attentive")

        return RiskAssessment(
            risk_score=round(score, 1),
            risk_level=risk_level,
            driver_status=driver_status,
            alert_category=alert_category,
            reasons=reasons,
        )
