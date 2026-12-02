"""Monitoring session tracking, timeline buffering, and CSV log persistence."""

from __future__ import annotations

import json
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config import LOGS_DIR
from src.alert_manager import AlertRecord
from src.feature_engineering import GeometricFeatures
from src.risk_engine import RiskAssessment
from src.temporal_analyzer import TemporalState


RISK_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


class SessionManager:
    """Records driver monitoring telemetry, alerts, and session summaries."""

    def __init__(self, source_label: str = "Live Webcam") -> None:
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        self.source_label = source_label
        self.start_time: Optional[datetime] = None
        self.end_time: Optional[datetime] = None
        self.timeline: List[Dict[str, Any]] = []
        self.alerts: List[Dict[str, Any]] = []
        self._last_sample_ts: float = -1e9

    def start(self) -> None:
        self.start_time = datetime.now()
        self.end_time = None
        self.timeline.clear()
        self.alerts.clear()
        self._last_sample_ts = -1e9

    def record_frame(
        self,
        t_rel_sec: float,
        state: TemporalState,
        geom: Optional[GeometricFeatures],
        risk: RiskAssessment,
        fps: float,
        sample_interval_sec: float = 0.25,
    ) -> None:
        """Record telemetry at a bounded cadence to keep memory light."""
        if (t_rel_sec - self._last_sample_ts) < sample_interval_sec and risk.risk_level == "LOW":
            return
        self._last_sample_ts = t_rel_sec

        self.timeline.append(
            {
                "timestamp": datetime.now().isoformat(timespec="milliseconds"),
                "elapsed_sec": round(t_rel_sec, 2),
                "face_detected": state.face_detected,
                "ear": geom.avg_ear if geom else 0.0,
                "mar": geom.mar if geom else 0.0,
                "head_pitch": geom.head_pitch if geom else 0.0,
                "head_yaw": geom.head_yaw if geom else 0.0,
                "gaze_direction": geom.gaze_direction if geom else "UNKNOWN",
                "eye_closed_prob": state.eye_closed_prob,
                "perclos": state.perclos,
                "blinks_total": state.total_blinks,
                "blink_rate_per_min": state.blink_rate_per_min,
                "yawn_count": state.yawn_count_in_window,
                "is_yawning": state.is_yawning,
                "drowsiness_score": state.drowsiness_score,
                "distraction_code": state.distraction_code,
                "distraction_label": state.distraction_label,
                "distraction_confidence": state.distraction_confidence,
                "risk_score": risk.risk_score,
                "risk_level": risk.risk_level,
                "driver_status": risk.driver_status,
                "reasons": "; ".join(risk.reasons),
                "fps": round(fps, 1),
            }
        )

    def record_alert(self, alert: AlertRecord) -> None:
        self.alerts.append(
            {
                "timestamp": alert.timestamp_iso,
                "category": alert.category,
                "severity": alert.severity,
                "risk_score": alert.risk_score,
                "message": alert.message,
                "reasons": alert.reasons,
            }
        )

    def finish(self) -> Dict[str, Any]:
        """Finalize session and persist CSV + JSON summary to outputs/logs."""
        self.end_time = datetime.now()
        summary = self.get_summary()
        if self.timeline:
            csv_path = LOGS_DIR / f"session_{self.session_id}.csv"
            self.to_dataframe().to_csv(csv_path, index=False)
            summary["timeline_csv"] = str(csv_path)

            summary_path = LOGS_DIR / f"session_{self.session_id}_summary.json"
            with summary_path.open("w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2)
            summary["summary_json"] = str(summary_path)
        if self.alerts:
            alerts_path = LOGS_DIR / f"session_{self.session_id}_alerts.csv"
            self.alerts_dataframe().to_csv(alerts_path, index=False)
            summary["alerts_csv"] = str(alerts_path)
        return summary

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.timeline)

    def alerts_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.alerts)

    def get_summary(self) -> Dict[str, Any]:
        start = self.start_time or datetime.now()
        end = self.end_time or datetime.now()
        duration_sec = max(0.0, (end - start).total_seconds())

        drowsy_warnings = sum(1 for a in self.alerts if a["category"] in ("drowsiness", "critical"))
        distraction_warnings = sum(1 for a in self.alerts if a["category"] in ("distraction", "phone"))

        highest_risk = "LOW"
        behaviours: List[str] = []
        risk_counts: Counter = Counter()

        for row in self.timeline:
            lvl = row["risk_level"]
            risk_counts[lvl] += 1
            if RISK_ORDER.get(lvl, 0) > RISK_ORDER.get(highest_risk, 0):
                highest_risk = lvl
            behaviours.append(row["distraction_label"])

        most_common = Counter(behaviours).most_common(1)[0][0] if behaviours else "N/A"
        avg_risk = (
            round(sum(r["risk_score"] for r in self.timeline) / len(self.timeline), 1)
            if self.timeline
            else 0.0
        )

        return {
            "session_id": self.session_id,
            "source": self.source_label,
            "start_time": start.isoformat(timespec="seconds"),
            "end_time": end.isoformat(timespec="seconds"),
            "duration_sec": round(duration_sec, 1),
            "frames_recorded": len(self.timeline),
            "total_warnings": len(self.alerts),
            "drowsiness_warnings": drowsy_warnings,
            "distraction_warnings": distraction_warnings,
            "highest_risk_level": highest_risk,
            "average_risk_score": avg_risk,
            "most_common_behaviour": most_common,
            "risk_distribution": dict(risk_counts),
        }


def list_saved_sessions() -> List[Dict[str, Any]]:
    """Read persisted session summary JSON files from outputs/logs."""
    summaries: List[Dict[str, Any]] = []
    if not LOGS_DIR.is_dir():
        return summaries

    for path in sorted(LOGS_DIR.glob("session_*_summary.json"), reverse=True):
        if not path.is_file():
            continue
        try:
            with path.open("r", encoding="utf-8") as fh:
                summary = json.load(fh)
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if isinstance(summary, dict) and isinstance(summary.get("session_id"), str):
            summaries.append(summary)
    return summaries
