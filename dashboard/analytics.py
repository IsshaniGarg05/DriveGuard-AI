"""Pages 3, 4 & 6: Drowsiness Analytics, Distraction Analytics, and Session Report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import BASE_DIR, LOGS_DIR
from dashboard.theme import render_disclaimer, render_kpi_card, status_badge_html
from src.session_manager import list_saved_sessions
from utils.report_generator import export_session_csv, generate_pdf_report


def _load_session_csv(
    session_meta: Dict[str, Any],
    path_key: str,
    fallback_suffix: str,
) -> pd.DataFrame:
    """Load a session CSV only when its saved or fallback path is a file."""
    saved_path = session_meta.get(path_key)
    if isinstance(saved_path, str) and saved_path.strip():
        path = Path(saved_path)
        if not path.is_absolute():
            path = BASE_DIR / path
        if path.is_file():
            return pd.read_csv(path)

    session_id = session_meta.get("session_id")
    if (
        not isinstance(session_id, str)
        or not session_id
        or Path(session_id).name != session_id
        or "/" in session_id
        or "\\" in session_id
    ):
        return pd.DataFrame()

    fallback_path = LOGS_DIR / f"session_{session_id}{fallback_suffix}.csv"
    if fallback_path.is_file():
        return pd.read_csv(fallback_path)
    return pd.DataFrame()


def _load_active_or_saved_session() -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Return (summary, timeline_df, alerts_df) from active session or saved logs."""
    saved = list_saved_sessions()
    options = []
    if "latest_session_summary" in st.session_state and st.session_state.get("latest_timeline_df") is not None:
        options.append(("Current / Most Recent Session", None))
    for s in saved:
        options.append((f"{s['session_id']} ({s.get('source', 'Session')})", s))

    if not options:
        return {}, pd.DataFrame(), pd.DataFrame()

    labels = [o[0] for o in options]
    choice = st.selectbox("Select Recorded Session", labels)
    idx = labels.index(choice)
    selected_meta = options[idx][1]

    if selected_meta is None:
        return (
            st.session_state["latest_session_summary"],
            st.session_state["latest_timeline_df"],
            st.session_state.get("latest_alerts_df", pd.DataFrame()),
        )

    df = _load_session_csv(selected_meta, "timeline_csv", "")
    alerts_df = _load_session_csv(selected_meta, "alerts_csv", "_alerts")
    return selected_meta, df, alerts_df


def render_drowsiness_analytics() -> None:
    st.title("Drowsiness Analytics")
    st.caption("Temporal ocular & oral fatigue indicators: Eye-State probability, EAR, MAR, PERCLOS, blinks, and yawns.")

    summary, df, _ = _load_active_or_saved_session()
    if df.empty:
        st.info("No session telemetry recorded yet. Run Live Webcam or Video Upload monitoring first.")
        render_disclaimer()
        return

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Avg Eye-Closed Prob", f"{df['eye_closed_prob'].mean()*100:.1f}%", "CNN + EAR fused")
    with k2:
        render_kpi_card("Peak PERCLOS", f"{df['perclos'].max()*100:.1f}%", "Rolling 30s closure")
    with k3:
        render_kpi_card("Total Blinks", str(int(df["blinks_total"].max())), f"Peak rate: {df['blink_rate_per_min'].max():.0f}/min")
    with k4:
        render_kpi_card("Peak Yawns / Min", str(int(df["yawn_count"].max())), f"Mean MAR: {df['mar'].mean():.2f}")

    c1, c2 = st.columns(2)
    with c1:
        fig_eye = go.Figure()
        fig_eye.add_trace(go.Scatter(x=df["elapsed_sec"], y=df["eye_closed_prob"], name="P(Closed)", line=dict(color="#F59E0B", width=2)))
        fig_eye.add_trace(go.Scatter(x=df["elapsed_sec"], y=df["drowsiness_score"], name="Drowsiness Score", line=dict(color="#EF4444", width=2)))
        fig_eye.update_layout(template="plotly_dark", title="Eye-State Probability & Drowsiness Timeline", xaxis_title="Time (s)", yaxis_title="Score (0–1)")
        st.plotly_chart(fig_eye, use_container_width=True)

    with c2:
        fig_ear = go.Figure()
        fig_ear.add_trace(go.Scatter(x=df["elapsed_sec"], y=df["ear"], name="EAR", line=dict(color="#06B6D4", width=2)))
        fig_ear.add_trace(go.Scatter(x=df["elapsed_sec"], y=df["mar"], name="MAR", line=dict(color="#A855F7", width=2)))
        fig_ear.update_layout(template="plotly_dark", title="Eye Aspect Ratio (EAR) & Mouth Aspect Ratio (MAR)", xaxis_title="Time (s)", yaxis_title="Ratio")
        st.plotly_chart(fig_ear, use_container_width=True)

    fig_perc = px.area(
        df,
        x="elapsed_sec",
        y="perclos",
        title="PERCLOS (Percentage of Eye Closure Over Rolling Window)",
        template="plotly_dark",
        color_discrete_sequence=["#3B82F6"],
    )
    st.plotly_chart(fig_perc, use_container_width=True)
    render_disclaimer()


def render_distraction_analytics() -> None:
    st.title("Distraction Analytics")
    st.caption("Driver behaviour breakdown, confidence trajectory, and most frequent distraction events.")

    summary, df, _ = _load_active_or_saved_session()
    if df.empty:
        st.info("No session telemetry recorded yet. Run Live Webcam or Video Upload monitoring first.")
        render_disclaimer()
        return

    latest_row = df.iloc[-1]
    counts = df["distraction_label"].value_counts().reset_index()
    counts.columns = ["Behaviour", "Samples"]

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Latest Behaviour", str(latest_row["distraction_label"]), f"Code: {latest_row['distraction_code']}")
    with k2:
        render_kpi_card("Latest Confidence", f"{float(latest_row['distraction_confidence'])*100:.1f}%", "Smoothed EMA")
    with k3:
        non_safe = df[df["distraction_code"] != "c0"]
        top_dist = non_safe["distraction_label"].mode().iloc[0] if not non_safe.empty else "None (Safe)"
        render_kpi_card("Top Distraction", str(top_dist), f"{len(non_safe)}/{len(df)} distracted samples")

    c1, c2 = st.columns(2)
    with c1:
        fig_bar = px.bar(
            counts,
            x="Samples",
            y="Behaviour",
            orientation="h",
            title="Detected Behaviour Distribution",
            template="plotly_dark",
            color="Samples",
            color_continuous_scale="Teal",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with c2:
        fig_pose = go.Figure()
        fig_pose.add_trace(go.Scatter(x=df["elapsed_sec"], y=df["head_yaw"], name="Head Yaw (deg)", line=dict(color="#38BDF8")))
        fig_pose.add_trace(go.Scatter(x=df["elapsed_sec"], y=df["head_pitch"], name="Head Pitch (deg)", line=dict(color="#F97316")))
        fig_pose.update_layout(template="plotly_dark", title="Head Pose Angles (Looking Away / Nodding)", xaxis_title="Time (s)", yaxis_title="Degrees")
        st.plotly_chart(fig_pose, use_container_width=True)

    st.subheader("Behaviour History Timeline")
    st.dataframe(
        df[["timestamp", "elapsed_sec", "distraction_label", "distraction_confidence", "gaze_direction", "risk_level"]].tail(50),
        use_container_width=True,
        hide_index=True,
    )
    render_disclaimer()


def render_session_report() -> None:
    st.title("Session Report & Export")
    st.caption("Review session safety metrics and export professional PDF and CSV reports.")

    summary, df, alerts_df = _load_active_or_saved_session()
    if not summary or df.empty:
        st.info("No completed session available yet. Run a Live Webcam or Video Upload session first.")
        render_disclaimer()
        return

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Duration", f"{summary.get('duration_sec', 0)} s", f"Source: {summary.get('source', '')}")
    with k2:
        render_kpi_card("Drowsiness Warnings", str(summary.get("drowsiness_warnings", 0)), "Prolonged closure / fatigue")
    with k3:
        render_kpi_card("Distraction Warnings", str(summary.get("distraction_warnings", 0)), "Phone / pose / activity")
    with k4:
        render_kpi_card("Highest Risk Level", str(summary.get("highest_risk_level", "LOW")), f"Top: {summary.get('most_common_behaviour', 'N/A')}")

    st.markdown(
        f"**Start:** `{summary.get('start_time')}` &nbsp;|&nbsp; "
        f"**End:** `{summary.get('end_time')}` &nbsp;|&nbsp; "
        f"**Highest Risk:** {status_badge_html(summary.get('highest_risk_level', 'LOW'))}",
        unsafe_allow_html=True,
    )

    fig_risk = px.line(
        df,
        x="elapsed_sec",
        y="risk_score",
        title="Session Risk Score Trajectory (0–100)",
        template="plotly_dark",
        color_discrete_sequence=["#EF4444"],
    )
    st.plotly_chart(fig_risk, use_container_width=True)

    c_csv, c_pdf = st.columns(2)
    with c_csv:
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        if st.button("Save CSV to outputs/reports/", use_container_width=True):
            p = export_session_csv(df, summary["session_id"])
            st.success(f"Saved CSV: `{p}`")
        st.download_button(
            "Download Session CSV",
            data=csv_bytes,
            file_name=f"driveguard_session_{summary['session_id']}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with c_pdf:
        if st.button("Generate PDF Report", type="primary", use_container_width=True):
            pdf_path = generate_pdf_report(summary, df, alerts_df)
            st.session_state["last_pdf_path"] = str(pdf_path)
            st.success(f"Generated PDF Report: `{pdf_path}`")

        last_pdf = st.session_state.get("last_pdf_path")
        if last_pdf and Path(last_pdf).is_file():
            with Path(last_pdf).open("rb") as fh:
                st.download_button(
                    "Download PDF Session Report",
                    data=fh.read(),
                    file_name=Path(last_pdf).name,
                    mime="application/pdf",
                    use_container_width=True,
                )

    render_disclaimer()
