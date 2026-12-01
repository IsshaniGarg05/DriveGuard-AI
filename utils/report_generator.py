"""PDF and CSV session report generation using ReportLab and Matplotlib."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import ACADEMIC_DISCLAIMER, MODEL_METADATA_PATH, REPORTS_DIR
from utils.metrics import load_model_metadata


def _render_session_charts(timeline_df: pd.DataFrame, out_dir: Path) -> List[Path]:
    """Generate timeline & risk charts for embedding in the PDF report."""
    paths: List[Path] = []
    if timeline_df.empty:
        return paths

    # 1. Risk & Drowsiness over time
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    ax.plot(
        timeline_df["elapsed_sec"],
        timeline_df["risk_score"],
        label="Risk Score (0-100)",
        color="#EF4444",
        linewidth=1.8,
    )
    ax.plot(
        timeline_df["elapsed_sec"],
        timeline_df["drowsiness_score"] * 100.0,
        label="Drowsiness Score (%)",
        color="#3B82F6",
        linewidth=1.5,
    )
    ax.set_xlabel("Session Elapsed Time (s)")
    ax.set_ylabel("Score")
    ax.set_title("Risk and Drowsiness Timeline")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="upper right")
    fig.tight_layout()
    p1 = out_dir / "session_risk_timeline.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths.append(p1)

    # 2. EAR & PERCLOS over time
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    ax.plot(timeline_df["elapsed_sec"], timeline_df["ear"], label="EAR", color="#06B6D4", lw=1.5)
    ax.plot(timeline_df["elapsed_sec"], timeline_df["perclos"], label="PERCLOS", color="#F59E0B", lw=1.5)
    ax.set_xlabel("Session Elapsed Time (s)")
    ax.set_ylabel("Metric Value")
    ax.set_title("Eye Aspect Ratio (EAR) & PERCLOS")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="upper right")
    fig.tight_layout()
    p2 = out_dir / "session_ear_perclos.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    paths.append(p2)

    return paths


def export_session_csv(timeline_df: pd.DataFrame, session_id: str) -> Path:
    """Export session timeline dataframe to outputs/reports CSV."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / f"driveguard_session_{session_id}.csv"
    timeline_df.to_csv(out_path, index=False)
    return out_path


def generate_pdf_report(
    summary: Dict[str, Any],
    timeline_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    output_path: Path | None = None,
) -> Path:
    """Create a multi-section PDF session report."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = REPORTS_DIR / f"driveguard_report_{summary.get('session_id', 'session')}.pdf"

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DGTitle",
        parent=styles["Title"],
        fontSize=20,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "DGH2",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = styles["BodyText"]

    story: List[Any] = []
    story.append(Paragraph("DriveGuard AI – Driver Monitoring Session Report", title_style))
    story.append(
        Paragraph(
            "Intelligent Driver Drowsiness & Distraction Detection System",
            styles["Italic"],
        )
    )
    story.append(Spacer(1, 0.15 * inch))

    # Session Details Table
    story.append(Paragraph("1. Session Overview", h2_style))
    overview_rows = [
        ["Session ID", str(summary.get("session_id", "N/A")), "Source", str(summary.get("source", "N/A"))],
        ["Start Time", str(summary.get("start_time", "N/A")), "End Time", str(summary.get("end_time", "N/A"))],
        ["Duration (s)", str(summary.get("duration_sec", 0.0)), "Frames Sampled", str(summary.get("frames_recorded", 0))],
        ["Highest Risk", str(summary.get("highest_risk_level", "LOW")), "Avg Risk Score", str(summary.get("average_risk_score", 0.0))],
        ["Drowsiness Warnings", str(summary.get("drowsiness_warnings", 0)), "Distraction Warnings", str(summary.get("distraction_warnings", 0))],
        ["Total Warnings", str(summary.get("total_warnings", 0)), "Top Behaviour", str(summary.get("most_common_behaviour", "N/A"))],
    ]
    tbl = Table(overview_rows, colWidths=[1.4 * inch, 1.9 * inch, 1.4 * inch, 1.9 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E2E8F0")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#E2E8F0")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(tbl)

    # Model Metadata
    story.append(Paragraph("2. Active Model Versions", h2_style))
    meta = load_model_metadata(MODEL_METADATA_PATH)
    model_rows = [["Component", "Architecture / Mode", "Test Accuracy", "Status"]]
    for key, label in (
        ("distraction", "Distraction Classifier"),
        ("eye_state", "Eye-State Classifier"),
        ("yawning", "Yawning Classifier"),
    ):
        info = meta.get(key, {})
        arch = info.get("best_architecture", "Not trained / Unavailable")
        acc = info.get("test_metrics", {}).get("accuracy", "N/A")
        status = info.get("status", "Unavailable (fallback active)" if key != "distraction" else "Unavailable")
        model_rows.append([label, str(arch), str(acc), str(status)])

    m_tbl = Table(model_rows, colWidths=[1.7 * inch, 2.0 * inch, 1.1 * inch, 1.8 * inch])
    m_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(m_tbl)

    # Risk Distribution
    story.append(Paragraph("3. Risk Distribution", h2_style))
    dist = summary.get("risk_distribution", {})
    if dist:
        dist_text = ", ".join(f"{k}: {v} samples" for k, v in dist.items())
    else:
        dist_text = "No timeline samples recorded."
    story.append(Paragraph(dist_text, body_style))

    # Charts
    with tempfile.TemporaryDirectory() as tmpdir:
        chart_paths = _render_session_charts(timeline_df, Path(tmpdir))
        if chart_paths:
            story.append(Paragraph("4. Telemetry Graphs", h2_style))
            for cp in chart_paths:
                story.append(RLImage(str(cp), width=6.5 * inch, height=2.5 * inch))
                story.append(Spacer(1, 0.1 * inch))

        # Alerts Table
        story.append(Paragraph("5. Recorded Warning Events", h2_style))
        if alerts_df.empty:
            story.append(Paragraph("No warning events were triggered during this session.", body_style))
        else:
            alert_rows = [["Timestamp", "Category", "Severity", "Risk", "Message"]]
            for _, row in alerts_df.head(25).iterrows():
                alert_rows.append(
                    [
                        str(row.get("timestamp", "")),
                        str(row.get("category", "")),
                        str(row.get("severity", "")),
                        str(row.get("risk_score", "")),
                        str(row.get("message", ""))[:55],
                    ]
                )
            a_tbl = Table(
                alert_rows,
                colWidths=[1.3 * inch, 0.9 * inch, 0.8 * inch, 0.6 * inch, 3.0 * inch],
            )
            a_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#991B1B")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                        ("PADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(a_tbl)

        # Observations & Disclaimer
        story.append(Paragraph("6. Key Observations", h2_style))
        obs: List[str] = []
        if summary.get("drowsiness_warnings", 0) > 0:
            obs.append(
                f"Drowsiness indicators triggered {summary['drowsiness_warnings']} alert(s); rest break recommended."
            )
        if summary.get("distraction_warnings", 0) > 0:
            obs.append(
                f"Distracted driving behaviours triggered {summary['distraction_warnings']} alert(s)."
            )
        if not obs:
            obs.append("Driver maintained predominantly alert and attentive posture throughout the session.")
        for item in obs:
            story.append(Paragraph(f"• {item}", body_style))

        story.append(Paragraph("7. Technical Disclaimer", h2_style))
        story.append(Paragraph(ACADEMIC_DISCLAIMER, styles["Italic"]))

        doc = SimpleDocTemplate(str(output_path), pagesize=A4, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
        doc.build(story)

    return output_path
