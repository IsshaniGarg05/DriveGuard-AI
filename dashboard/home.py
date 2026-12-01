"""Page 1: Home / Overview and System Diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict

import pandas as pd
import streamlit as st

from config import (
    DISTRACTION_MODEL_PATH,
    EYE_STATE_MODEL_PATH,
    FACE_LANDMARKER_TASK_PATH,
    MODEL_METADATA_PATH,
    PROCESSED_DATA_DIR,
    YAWNING_MODEL_PATH,
)
from dashboard.theme import render_disclaimer, render_kpi_card, status_badge_html
from src.camera import probe_available_cameras
from src.session_manager import list_saved_sessions
from utils.metrics import load_model_metadata


def _load_dataset_summary(task: str) -> Dict[str, Any]:
    path = PROCESSED_DATA_DIR / task / "preprocessing_metadata.json"
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def render_home(on_start_monitoring: Callable[[], None]) -> None:
    st.title("DriveGuard AI")
    st.caption("Intelligent Driver Drowsiness, Distraction & Road Safety Monitoring Platform")

    sessions = list_saved_sessions()
    total_sessions = len(sessions)
    total_warnings = sum(int(s.get("total_warnings", 0)) for s in sessions)
    meta = load_model_metadata(MODEL_METADATA_PATH)

    trained_models = sum(
        1 for p in (EYE_STATE_MODEL_PATH, YAWNING_MODEL_PATH, DISTRACTION_MODEL_PATH) if p.exists()
    )

    col_intro, col_cta = st.columns([3, 1])
    with col_intro:
        st.markdown(
            """
            <div class="dg-card">
                <h4 style="margin-top:0;color:#38BDF8;">Real-Time Multi-Modal Driver Safety Architecture</h4>
                <p style="margin-bottom:0.4rem;color:#CBD5E1;">
                    DriveGuard AI combines <b>MediaPipe 478-point facial landmark tracking</b>,
                    <b>geometric ocular/oral/head-pose analytics</b> (EAR, MAR, PERCLOS, PnP pitch/yaw, iris gaze),
                    and <b>Deep Learning CNNs</b> (Custom CNN &amp; MobileNetV2) inside a temporal persistence
                    and calibrated risk engine.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_cta:
        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        if st.button("Start Live Monitoring", type="primary", use_container_width=True):
            on_start_monitoring()

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "System Readiness",
            "OPERATIONAL" if FACE_LANDMARKER_TASK_PATH.exists() else "DEGRADED",
            "MediaPipe FaceLandmarker + CV Engine",
        )
    with k2:
        render_kpi_card(
            "Trained CNN Models",
            f"{trained_models} / 3",
            "Saved .keras weights verified",
        )
    with k3:
        render_kpi_card(
            "Recorded Sessions",
            str(total_sessions),
            "Persisted in outputs/logs/",
        )
    with k4:
        render_kpi_card(
            "Total Warnings Logged",
            str(total_warnings),
            "Across all monitoring runs",
        )

    st.subheader("Component & Model Diagnostics")
    diag_rows = [
        {
            "Component": "MediaPipe FaceLandmarker",
            "Artifact": str(FACE_LANDMARKER_TASK_PATH.name),
            "Status": "Operational" if FACE_LANDMARKER_TASK_PATH.exists() else "Missing (Haar fallback)",
            "Notes": "478-point face & iris mesh for EAR, MAR, Pose, Gaze",
        },
        {
            "Component": "Eye-State CNN",
            "Artifact": str(EYE_STATE_MODEL_PATH.name),
            "Status": "Operational" if EYE_STATE_MODEL_PATH.exists() else "Unavailable (EAR fallback)",
            "Notes": (
                f"{meta.get('eye_state', {}).get('best_architecture', 'N/A')} | "
                f"Test Acc: {meta.get('eye_state', {}).get('test_metrics', {}).get('accuracy', 'N/A')}"
            ),
        },
        {
            "Component": "Yawning CNN",
            "Artifact": str(YAWNING_MODEL_PATH.name),
            "Status": "Operational" if YAWNING_MODEL_PATH.exists() else "Unavailable (MAR fallback)",
            "Notes": (
                f"{meta.get('yawning', {}).get('best_architecture', 'N/A')} | "
                f"Test Acc: {meta.get('yawning', {}).get('test_metrics', {}).get('accuracy', 'N/A')}"
            ),
        },
        {
            "Component": "Distraction CNN (10-Class)",
            "Artifact": str(DISTRACTION_MODEL_PATH.name),
            "Status": "Operational" if DISTRACTION_MODEL_PATH.exists() else "Dataset Required (Pose/Gaze active)",
            "Notes": (
                f"{meta.get('distraction', {}).get('best_architecture', 'Requires State Farm dataset')} | "
                f"Test Acc: {meta.get('distraction', {}).get('test_metrics', {}).get('accuracy', 'N/A')}"
            ),
        },
    ]
    st.dataframe(pd.DataFrame(diag_rows), use_container_width=True, hide_index=True)

    # Hardware / Camera Probe
    with st.expander("Camera Hardware Diagnostics", expanded=False):
        if st.button("Probe Local Webcams"):
            cams = probe_available_cameras(max_index=2)
            if cams:
                st.success(f"Detected available camera indices: {cams}")
            else:
                st.warning("No active webcam detected (or permission blocked). You can still use Video Upload Mode.")

    # Dataset Summary
    st.subheader("Verified Dataset Inventory")
    d_cols = st.columns(3)
    for col, task_key, title in zip(
        d_cols,
        ("eye_state", "yawning", "distraction"),
        ("Dataset B: Open/Closed Eye", "Dataset D: Yawning Detection", "Dataset A: State Farm 10-Class"),
    ):
        with col:
            ds = _load_dataset_summary(task_key)
            if ds:
                sc = ds.get("split_counts", {})
                total = sum(sc.values())
                st.markdown(
                    f"""
                    <div class="dg-card">
                        <div class="dg-kpi-label">{title}</div>
                        <div style="margin:0.4rem 0;">{status_badge_html("Loaded & Split")}</div>
                        <div style="font-size:0.88rem;color:#CBD5E1;">
                            Valid images: <b>{total:,}</b><br/>
                            Split (70/15/15): {sc.get('train',0)} / {sc.get('val',0)} / {sc.get('test',0)}<br/>
                            Subject-independent: <b>{ds.get('subject_independent', False)}</b>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="dg-card">
                        <div class="dg-kpi-label">{title}</div>
                        <div style="margin:0.4rem 0;">{status_badge_html("Pending User Supply")}</div>
                        <div style="font-size:0.85rem;color:#94A3B8;">
                            Place dataset in <code>data/{task_key}/</code> and run preprocessing/training.
                            See <code>docs/dataset_documentation.md</code>.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    render_disclaimer()
