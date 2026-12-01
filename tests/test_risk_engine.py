"""Unit tests for temporal filtering, risk engine scoring, and alert cooldown."""

from __future__ import annotations

import numpy as np

from config import DriveGuardSettings
from src.alert_manager import AlertManager
from src.feature_engineering import GeometricFeatures
from src.risk_engine import RiskEngine
from src.temporal_analyzer import TemporalAnalyzer


def _make_geom(
    ear: float = 0.30,
    mar: float = 0.25,
    pitch: float = 0.0,
    yaw: float = 0.0,
    gaze_x: float = 0.0,
) -> GeometricFeatures:
    return GeometricFeatures(
        left_ear=ear,
        right_ear=ear,
        avg_ear=ear,
        mar=mar,
        head_pitch=pitch,
        head_yaw=yaw,
        head_roll=0.0,
        gaze_offset_x=gaze_x,
        gaze_offset_y=0.0,
        gaze_direction="CENTER",
        left_eye_bbox=(0, 0, 20, 20),
        right_eye_bbox=(30, 0, 50, 20),
        mouth_bbox=(10, 30, 40, 50),
    )


def test_normal_blink_is_not_classified_as_drowsy() -> None:
    settings = DriveGuardSettings(normal_blink_max_sec=0.40, prolonged_eye_closure_sec=1.50)
    ta = TemporalAnalyzer(settings)
    risk_eng = RiskEngine(settings)

    # Open eyes for 1.0s
    for t in np.linspace(0.0, 1.0, 11):
        st = ta.update(float(t), True, _make_geom(ear=0.32), eye_cnn_closed_prob=0.05)
    # Normal short blink of 0.25s
    for t in (1.1, 1.2, 1.3):
        st = ta.update(t, True, _make_geom(ear=0.12), eye_cnn_closed_prob=0.95)
        assert not st.prolonged_eye_closure
    # Reopen eyes
    st = ta.update(1.4, True, _make_geom(ear=0.32), eye_cnn_closed_prob=0.05)
    assert st.total_blinks == 1
    assert not st.drowsy_state
    assert risk_eng.evaluate(st).risk_level == "LOW"


def test_prolonged_eye_closure_and_critical_escalation() -> None:
    settings = DriveGuardSettings(prolonged_eye_closure_sec=1.50)
    ta = TemporalAnalyzer(settings)
    risk_eng = RiskEngine(settings)

    # Sustained closed eyes + head nod for 2.0s
    for t in np.linspace(0.0, 2.0, 21):
        st = ta.update(
            float(t),
            True,
            _make_geom(ear=0.12, pitch=24.0),
            eye_cnn_closed_prob=0.95,
        )

    assert st.prolonged_eye_closure
    assert st.is_head_nodding
    assert st.drowsy_state
    assessment = risk_eng.evaluate(st)
    assert assessment.risk_level == "CRITICAL"
    assert assessment.risk_score >= 80.0
    assert assessment.driver_status == "Critical"


def test_low_confidence_distraction_filtered_and_phone_triggers_high() -> None:
    settings = DriveGuardSettings(distraction_conf_threshold=0.55, distraction_persistence_sec=1.5)
    ta = TemporalAnalyzer(settings)
    risk_eng = RiskEngine(settings)

    # Low confidence phone prediction (<0.55) should fall back to c0 (safe driving)
    low_conf = np.zeros(10, dtype=float)
    low_conf[0] = 0.45
    low_conf[1] = 0.40
    low_conf[2] = 0.15
    st_low = ta.update(0.5, True, _make_geom(), eye_cnn_closed_prob=0.05, distraction_probs_vec=low_conf)
    assert st_low.distraction_code == "c0"

    # High confidence texting right (c1) sustained for 2.0s
    ta.reset()
    high_phone = np.zeros(10, dtype=float)
    high_phone[1] = 0.92
    high_phone[0] = 0.08
    for t in np.linspace(0.0, 2.0, 11):
        st_phone = ta.update(float(t), True, _make_geom(), eye_cnn_closed_prob=0.05, distraction_probs_vec=high_phone)

    assert st_phone.persistent_distraction
    assert st_phone.distraction_code == "c1"
    assessment = risk_eng.evaluate(st_phone)
    assert assessment.risk_level in ("MEDIUM", "HIGH", "CRITICAL")
    assert assessment.alert_category == "phone"


def test_alert_cooldown_and_mute() -> None:
    settings = DriveGuardSettings(alert_cooldown_sec=5.0, sound_enabled=True)
    mgr = AlertManager(settings, enable_audio_thread=False)
    ta = TemporalAnalyzer(settings)
    risk_eng = RiskEngine(settings)

    for t in np.linspace(0.0, 1.8, 10):
        st = ta.update(float(t), True, _make_geom(ear=0.12), eye_cnn_closed_prob=0.95)
    assess = risk_eng.evaluate(st)

    first = mgr.maybe_trigger(assess, now_ts=10.0)
    second_within_cd = mgr.maybe_trigger(assess, now_ts=12.0)
    third_after_cd = mgr.maybe_trigger(assess, now_ts=16.0)

    assert first is not None
    assert second_within_cd is None
    assert third_after_cd is not None

    mgr.set_muted(True)
    fourth_muted = mgr.maybe_trigger(assess, now_ts=25.0)
    assert fourth_muted is not None
    assert not fourth_muted.audible
