"""Tests for safe loading and exporting of session reports."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import dashboard.analytics as analytics
import src.session_manager as session_manager
import utils.report_generator as report_generator
from utils.metrics import load_model_metadata


def test_load_session_csv_uses_logs_fallback_for_blank_saved_path(
    tmp_path: Path, monkeypatch
) -> None:
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    fallback_path = logs_dir / "session_session-1.csv"
    fallback_path.write_text("value\n7\n", encoding="utf-8")
    monkeypatch.setattr(analytics, "LOGS_DIR", logs_dir)

    result = analytics._load_session_csv(
        {"session_id": "session-1", "timeline_csv": ""},
        "timeline_csv",
        "",
    )

    assert result.to_dict(orient="records") == [{"value": 7}]


def test_load_session_csv_ignores_directory_and_missing_paths(
    tmp_path: Path, monkeypatch
) -> None:
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    directory_path = logs_dir / "not-a-csv"
    directory_path.mkdir()
    monkeypatch.setattr(analytics, "LOGS_DIR", logs_dir)

    result = analytics._load_session_csv(
        {"session_id": "missing", "timeline_csv": str(directory_path)},
        "timeline_csv",
        "",
    )

    assert result.empty


def test_list_saved_sessions_handles_missing_and_directory_entries(
    tmp_path: Path, monkeypatch
) -> None:
    missing_logs = tmp_path / "missing"
    monkeypatch.setattr(session_manager, "LOGS_DIR", missing_logs)
    assert session_manager.list_saved_sessions() == []

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "session_directory_summary.json").mkdir()
    summary = {"session_id": "saved-session", "source": "test"}
    (logs_dir / "session_saved-session_summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    monkeypatch.setattr(session_manager, "LOGS_DIR", logs_dir)

    assert session_manager.list_saved_sessions() == [summary]


def test_model_metadata_loader_ignores_directory(tmp_path: Path) -> None:
    metadata_directory = tmp_path / "model_metadata.json"
    metadata_directory.mkdir()

    assert load_model_metadata(metadata_directory) == {}


def test_session_csv_and_pdf_exports_still_work(tmp_path: Path, monkeypatch) -> None:
    reports_dir = tmp_path / "reports"
    monkeypatch.setattr(report_generator, "REPORTS_DIR", reports_dir)
    timeline = pd.DataFrame(
        {
            "elapsed_sec": [0.0, 1.0],
            "risk_score": [5.0, 10.0],
            "drowsiness_score": [0.05, 0.1],
            "ear": [0.3, 0.28],
            "perclos": [0.0, 0.02],
        }
    )
    summary = {"session_id": "export-test", "risk_distribution": {"LOW": 2}}

    csv_path = report_generator.export_session_csv(timeline, "export-test")
    pdf_path = report_generator.generate_pdf_report(
        summary, timeline, pd.DataFrame()
    )

    assert pd.read_csv(csv_path).equals(timeline)
    assert pdf_path.is_file()
    assert pdf_path.read_bytes().startswith(b"%PDF")
