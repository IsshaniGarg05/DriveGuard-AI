"""Page 7: Settings and Threshold Configuration."""

from __future__ import annotations

import streamlit as st

from config import DriveGuardSettings, load_settings, save_settings
from dashboard.theme import render_disclaimer


def render_settings() -> DriveGuardSettings:
    st.title("System Settings & Thresholds")
    st.caption("Configure camera capture, geometric & temporal thresholds, risk levels, and audio alerts.")

    current: DriveGuardSettings = st.session_state.get("settings", load_settings())

    with st.form("driveguard_settings_form"):
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Camera & Performance")
            camera_index = st.number_input("Camera Index", min_value=0, max_value=10, value=int(current.camera_index))
            res_options = [(640, 480), (800, 600), (1280, 720)]
            curr_res = (current.frame_width, current.frame_height)
            res_idx = res_options.index(curr_res) if curr_res in res_options else 0
            selected_res = st.selectbox(
                "Camera Resolution",
                res_options,
                index=res_idx,
                format_func=lambda r: f"{r[0]} x {r[1]}",
            )
            mirror_webcam = st.checkbox("Mirror Webcam Horizontally", value=bool(current.mirror_webcam))
            distraction_stride = st.slider(
                "Distraction CNN Frame Stride", 1, 10, int(current.distraction_frame_stride),
                help="Run full-frame distraction CNN every N frames to maintain high FPS on CPU.",
            )
            eye_stride = st.slider("Eye-State CNN Frame Stride", 1, 6, int(current.eye_frame_stride))
            yawn_stride = st.slider("Yawning CNN Frame Stride", 1, 8, int(current.yawn_frame_stride))

            st.subheader("Audio & Alerting")
            sound_enabled = st.checkbox("Enable Audio Warning Tones", value=bool(current.sound_enabled))
            voice_enabled = st.checkbox("Enable Voice Announcements (TTS)", value=bool(current.voice_enabled))
            alert_cooldown = st.slider("Alert Cooldown (seconds)", 2.0, 20.0, float(current.alert_cooldown_sec), 0.5)

        with c2:
            st.subheader("Geometric & Temporal Thresholds")
            ear_threshold = st.slider("EAR Closed Threshold", 0.14, 0.34, float(current.ear_threshold), 0.01)
            mar_threshold = st.slider("MAR Yawn Threshold", 0.40, 0.85, float(current.mar_threshold), 0.02)
            prolonged_closure = st.slider(
                "Prolonged Eye Closure Duration (s)", 0.8, 4.0, float(current.prolonged_eye_closure_sec), 0.1
            )
            perclos_threshold = st.slider("PERCLOS Fatigue Threshold", 0.10, 0.60, float(current.perclos_threshold), 0.05)
            perclos_window = st.slider("PERCLOS Rolling Window (s)", 10.0, 60.0, float(current.perclos_window_sec), 5.0)
            yawn_min_dur = st.slider("Yawn Min Duration (s)", 0.5, 3.0, float(current.yawn_min_duration_sec), 0.1)
            head_pitch_nod = st.slider("Head Nod Pitch Threshold (deg)", 10.0, 35.0, float(current.head_pitch_nod_deg), 1.0)
            head_yaw_away = st.slider("Head Yaw Looking-Away Threshold (deg)", 15.0, 45.0, float(current.head_yaw_away_deg), 1.0)
            distraction_persist = st.slider("Distraction Persistence (s)", 0.5, 5.0, float(current.distraction_persistence_sec), 0.25)

            st.subheader("Risk Level Cutoffs (0–100)")
            risk_low_max = st.slider("LOW Max Score", 10.0, 40.0, float(current.risk_low_max), 1.0)
            risk_medium_max = st.slider("MEDIUM Max Score", 35.0, 70.0, float(current.risk_medium_max), 1.0)
            risk_high_max = st.slider("HIGH Max Score", 60.0, 95.0, float(current.risk_high_max), 1.0)

        col_save, col_reset = st.columns(2)
        submitted = col_save.form_submit_button("Save Settings", type="primary", use_container_width=True)
        reset_btn = col_reset.form_submit_button("Reset to Defaults", use_container_width=True)

    if reset_btn:
        defaults = DriveGuardSettings()
        save_settings(defaults)
        st.session_state["settings"] = defaults
        st.success("Restored default settings.")
        return defaults

    if submitted:
        updated = DriveGuardSettings(
            camera_index=int(camera_index),
            frame_width=int(selected_res[0]),
            frame_height=int(selected_res[1]),
            mirror_webcam=bool(mirror_webcam),
            distraction_frame_stride=int(distraction_stride),
            eye_frame_stride=int(eye_stride),
            yawn_frame_stride=int(yawn_stride),
            ear_threshold=float(ear_threshold),
            mar_threshold=float(mar_threshold),
            prolonged_eye_closure_sec=float(prolonged_closure),
            perclos_threshold=float(perclos_threshold),
            perclos_window_sec=float(perclos_window),
            yawn_min_duration_sec=float(yawn_min_dur),
            head_pitch_nod_deg=float(head_pitch_nod),
            head_yaw_away_deg=float(head_yaw_away),
            distraction_persistence_sec=float(distraction_persist),
            risk_low_max=float(risk_low_max),
            risk_medium_max=float(min(risk_medium_max, risk_high_max - 5.0)),
            risk_high_max=float(risk_high_max),
            alert_cooldown_sec=float(alert_cooldown),
            sound_enabled=bool(sound_enabled),
            voice_enabled=bool(voice_enabled),
        )
        save_settings(updated)
        st.session_state["settings"] = updated
        st.success("Configuration saved and applied.")
        return updated

    render_disclaimer()
    return current
