"""Shared Dark Navy & Cyan Automotive UI styling for DriveGuard AI."""

from __future__ import annotations

import streamlit as st

from config import ACADEMIC_DISCLAIMER


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* App background & typography */
        .stApp {
            background: radial-gradient(circle at top right, #0F1E3A 0%, #070C17 55%, #050811 100%);
            color: #E2E8F0;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0B1221 0%, #070B14 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.15);
        }
        .dg-card {
            background: rgba(17, 24, 39, 0.85);
            border: 1px solid rgba(56, 189, 248, 0.20);
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        .dg-card:hover {
            border-color: rgba(6, 182, 212, 0.50);
        }
        .dg-kpi-label {
            font-size: 0.78rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #94A3B8;
            margin-bottom: 0.2rem;
        }
        .dg-kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .dg-kpi-sub {
            font-size: 0.8rem;
            color: #38BDF8;
            margin-top: 0.15rem;
        }
        .dg-badge {
            display: inline-block;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.85rem;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }
        .dg-awake { background: rgba(16, 185, 129, 0.18); color: #34D399; border: 1px solid #10B981; }
        .dg-drowsy { background: rgba(245, 158, 11, 0.20); color: #FBBF24; border: 1px solid #F59E0B; }
        .dg-distracted { background: rgba(249, 115, 22, 0.20); color: #FB923C; border: 1px solid #F97316; }
        .dg-critical { background: rgba(239, 68, 68, 0.25); color: #F87171; border: 1px solid #EF4444; }
        .dg-neutral { background: rgba(148, 163, 184, 0.18); color: #CBD5E1; border: 1px solid #64748B; }
        .dg-disclaimer {
            background: rgba(30, 58, 138, 0.22);
            border-left: 4px solid #38BDF8;
            padding: 0.75rem 1rem;
            border-radius: 6px;
            font-size: 0.85rem;
            color: #CBD5E1;
            margin-top: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    st.markdown(
        f"""
        <div class="dg-card">
            <div class="dg-kpi-label">{label}</div>
            <div class="dg-kpi-value">{value}</div>
            <div class="dg-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(status: str) -> str:
    s = status.lower()
    if "awake" in s or "low" in s:
        cls = "dg-awake"
    elif "drowsy" in s or "medium" in s:
        cls = "dg-drowsy"
    elif "distracted" in s or "high" in s:
        cls = "dg-distracted"
    elif "critical" in s:
        cls = "dg-critical"
    else:
        cls = "dg-neutral"
    return f'<span class="dg-badge {cls}">{status}</span>'


def render_disclaimer() -> None:
    st.markdown(f'<div class="dg-disclaimer">{ACADEMIC_DISCLAIMER}</div>', unsafe_allow_html=True)
