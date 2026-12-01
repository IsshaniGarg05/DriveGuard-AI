"""Page 2: Live Driver Monitoring (Webcam Mode & Video Upload Mode)."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from config import DriveGuardSettings, REPORTS_DIR, load_settings
from dashboard.theme import render_disclaimer, render_kpi_card, status_badge_html
from src.camera import VideoStream
from src.pipeline import DriveGuardPipeline
from src.session_manager import SessionManager


@st.cache_resource
def get_shared_pipeline() -> DriveGuardPipeline:
    """Load ML models and MediaPipe FaceLandmarker exactly once per app session."""
    settings = load_settings()
    return DriveGuardPipeline(settings=settings, enable_audio_thread=True)


def _render_live_telemetry_panel(
    status_slot,
    metrics_slot,
    reasons_slot,
    alerts_slot,
    result,
    pipeline: DriveGuardPipeline,
    session: SessionManager,
) -> None:
    t = result.temporal
    r = result.risk
    g = result.geom

    with status_slot.container():
        c_s, c_r = st.columns(2)
        with c_s:
            st.markdown(f"**Driver State:** &nbsp; {status_badge_html(r.driver_status)}", unsafe_allow_html=True)
        with c_r:
            st.markdown(f"**Risk Level:** &nbsp; {status_badge_html(f'{r.risk_level} ({r.risk_score:.0f}/100)')}", unsafe_allow_html=True)

    eye_txt = "CLOSED" if t.is_eye_closed else "OPEN"
    audio_txt = "MUTED" if pipeline.alert_manager.muted else "ACTIVE"
    distraction_prob = t.distraction_confidence if t.distraction_code != "c0" else (1.0 - t.distraction_probs.get("Safe driving", 1.0))

    with metrics_slot.container():
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Eye State", eye_txt, f"P(Closed): {t.eye_closed_prob*100:.0f}% | EAR: {g.avg_ear if g else 0:.2f}")
        with m2:
            render_kpi_card("Drowsiness Score", f"{t.drowsiness_score*100:.0f}%", f"PERCLOS: {t.perclos*100:.0f}% | Yawns: {t.yawn_count_in_window}")
        with m3:
            render_kpi_card("Driver Activity", t.distraction_label[:22], f"Distraction Prob: {distraction_prob*100:.0f}%")
        with m4:
            render_kpi_card("Performance & Audio", f"{result.measured_fps:.1f} FPS", f"Audio: {audio_txt} | {result.total_latency_ms:.0f} ms")

    with reasons_slot.container():
        st.info("**Risk Justification:** " + " • ".join(r.reasons))

    if session.alerts:
        with alerts_slot.container():
            st.markdown("**Recent Warning Events**")
            st.dataframe(
                pd.DataFrame(session.alerts[-6:][::-1]),
                use_container_width=True,
                hide_index=True,
            )


def _run_webcam_mode(pipeline: DriveGuardPipeline, settings: DriveGuardSettings) -> None:
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.2, 2.4])
    start_btn = c1.button("Start Webcam", type="primary", use_container_width=True)
    stop_btn = c2.button("Stop Monitoring", use_container_width=True)
    mute_toggle = c3.checkbox("Mute Audio", value=pipeline.alert_manager.muted)
    pipeline.alert_manager.set_muted(mute_toggle)
    c4.caption(
        f"Cam #{settings.camera_index} ({settings.frame_width}x{settings.frame_height}) | "
        f"Cooldown: {settings.alert_cooldown_sec:.1f}s"
    )

    if start_btn:
        st.session_state["monitoring_active"] = True
    if stop_btn:
        st.session_state["monitoring_active"] = False

    video_slot = st.empty()
    status_slot = st.empty()
    metrics_slot = st.empty()
    reasons_slot = st.empty()
    alerts_slot = st.empty()

    if not st.session_state.get("monitoring_active", False):
        st.info("Click **Start Webcam** to begin real-time driver monitoring, or switch to **Video Upload Mode**.")
        return

    stream = VideoStream(
        source=int(settings.camera_index),
        width=int(settings.frame_width),
        height=int(settings.frame_height),
        mirror=bool(settings.mirror_webcam),
    )
    ok, msg = stream.open()
    if not ok:
        st.session_state["monitoring_active"] = False
        st.error(msg)
        return

    pipeline.reset_state()
    session = SessionManager(source_label=f"Live Webcam #{settings.camera_index}")
    session.start()
    t0 = time.monotonic()

    try:
        while st.session_state.get("monitoring_active", False):
            ok_frame, frame = stream.read()
            if not ok_frame or frame is None:
                st.warning("Camera frame dropped or stream ended.")
                break

            t_rel = time.monotonic() - t0
            res = pipeline.process_frame(frame, timestamp_sec=time.monotonic(), draw_overlay=True)
            session.record_frame(t_rel, res.temporal, res.geom, res.risk, res.measured_fps)
            if res.alert is not None:
                session.record_alert(res.alert)

            rgb = cv2.cvtColor(res.annotated_frame, cv2.COLOR_BGR2RGB)
            video_slot.image(rgb, channels="RGB", use_container_width=True)
            _render_live_telemetry_panel(
                status_slot, metrics_slot, reasons_slot, alerts_slot, res, pipeline, session
            )
    finally:
        stream.release()
        summary = session.finish()
        st.session_state["latest_session_summary"] = summary
        st.session_state["latest_timeline_df"] = session.to_dataframe()
        st.session_state["latest_alerts_df"] = session.alerts_dataframe()
        st.session_state["monitoring_active"] = False


def _run_video_upload_mode(pipeline: DriveGuardPipeline, settings: DriveGuardSettings) -> None:
    uploaded = st.file_uploader(
        "Upload Driver Video (MP4, AVI, MOV, MKV)",
        type=["mp4", "avi", "mov", "mkv"],
    )
    c1, c2 = st.columns(2)
    export_annotated = c1.checkbox("Export Annotated Video (MP4)", value=True)
    frame_step = c2.slider(
        "Process Every N-th Frame", 1, 5, 1,
        help="Set >1 on long high-FPS videos for faster batch analysis.",
    )

    if uploaded is None:
        st.info("Upload a recorded driving clip to run the complete DriveGuard AI detection pipeline.")
        return

    if st.button("Analyze Uploaded Video", type="primary"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp_in:
            tmp_in.write(uploaded.read())
            in_path = Path(tmp_in.name)

        stream = VideoStream(source=str(in_path), mirror=False)
        ok, msg = stream.open()
        if not ok:
            st.error(msg)
            return

        total_frames = max(stream.total_frames, 1)
        src_fps = stream.source_fps
        pipeline.reset_state()
        session = SessionManager(source_label=f"Video Upload: {uploaded.name}")
        session.start()

        out_video_path: Path | None = None
        writer = None

        prog = st.progress(0.0, text="Initializing video analysis...")
        preview_slot = st.empty()
        status_slot = st.empty()
        metrics_slot = st.empty()
        reasons_slot = st.empty()
        alerts_slot = st.empty()

        frame_idx = 0
        try:
            while True:
                ok_f, frame = stream.read()
                if not ok_f or frame is None:
                    break
                frame_idx += 1
                if frame_idx % frame_step != 0:
                    continue

                if export_annotated and writer is None:
                    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
                    out_video_path = REPORTS_DIR / f"annotated_{session.session_id}.mp4"
                    h, w = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_video_path), fourcc, max(src_fps / frame_step, 5.0), (w, h))

                t_vid = frame_idx / src_fps
                res = pipeline.process_frame(frame, timestamp_sec=t_vid, draw_overlay=True)
                session.record_frame(t_vid, res.temporal, res.geom, res.risk, res.measured_fps)
                if res.alert is not None:
                    session.record_alert(res.alert)

                if writer is not None:
                    writer.write(res.annotated_frame)

                if frame_idx % 5 == 0 or frame_idx == 1:
                    prog.progress(min(1.0, frame_idx / total_frames), text=f"Processing frame {frame_idx}/{total_frames}")
                    preview_slot.image(cv2.cvtColor(res.annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                    _render_live_telemetry_panel(
                        status_slot, metrics_slot, reasons_slot, alerts_slot, res, pipeline, session
                    )
        finally:
            stream.release()
            if writer is not None:
                writer.release()
            in_path.unlink(missing_ok=True)

        prog.progress(1.0, text="Video analysis complete!")
        summary = session.finish()
        st.session_state["latest_session_summary"] = summary
        st.session_state["latest_timeline_df"] = session.to_dataframe()
        st.session_state["latest_alerts_df"] = session.alerts_dataframe()

        st.success(
            f"Analyzed {frame_idx} frames | Highest Risk: **{summary['highest_risk_level']}** | "
            f"Warnings: **{summary['total_warnings']}**"
        )
        if out_video_path is not None and out_video_path.exists():
            with out_video_path.open("rb") as fh:
                st.download_button(
                    "Download Annotated Video (MP4)",
                    data=fh.read(),
                    file_name=out_video_path.name,
                    mime="video/mp4",
                )


def render_live_monitor() -> None:
    st.title("Live Driver Monitoring")
    st.caption("Real-time webcam inference and recorded video analysis using the unified DriveGuard AI pipeline.")

    settings = st.session_state.get("settings", load_settings())
    pipeline = get_shared_pipeline()
    pipeline.update_settings(settings)

    mode = st.radio(
        "Monitoring Source",
        ["Live Webcam", "Video Upload Mode"],
        horizontal=True,
    )

    if mode == "Live Webcam":
        _run_webcam_mode(pipeline, settings)
    else:
        _run_video_upload_mode(pipeline, settings)

    render_disclaimer()
