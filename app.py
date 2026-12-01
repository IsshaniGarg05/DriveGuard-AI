"""DriveGuard AI - Main Streamlit Application Entrypoint."""

from __future__ import annotations

import streamlit as st

from config import load_settings
from dashboard.analytics import (
    render_distraction_analytics,
    render_drowsiness_analytics,
    render_session_report,
)
from dashboard.home import render_home
from dashboard.live_monitor import render_live_monitor
from dashboard.model_performance import render_model_performance
from dashboard.settings import render_settings
from dashboard.theme import inject_custom_css

st.set_page_config(
    page_title="DriveGuard AI | Driver Monitoring & Safety",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


PAGES = [
    "Home / Overview",
    "Live Driver Monitoring",
    "Drowsiness Analytics",
    "Distraction Analytics",
    "Model Performance",
    "Session Report",
    "Settings",
]


def main() -> None:
    inject_custom_css()

    if "settings" not in st.session_state:
        st.session_state["settings"] = load_settings()
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = PAGES[0]

    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.4rem 0 0.8rem 0;">
                <div style="font-size:1.35rem;font-weight:800;color:#38BDF8;letter-spacing:0.03em;">
                    🛡️ DriveGuard AI
                </div>
                <div style="font-size:0.78rem;color:#94A3B8;">
                    Driver Drowsiness &amp; Distraction Suite
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected = st.radio(
            "Navigation",
            PAGES,
            index=PAGES.index(st.session_state["active_page"]),
            label_visibility="collapsed",
        )
        st.session_state["active_page"] = selected

        st.markdown("---")
        st.caption("Academic Research Prototype")
        st.caption("Local Frame Processing • Privacy Preserved")

    def _go_live() -> None:
        st.session_state["active_page"] = "Live Driver Monitoring"
        st.rerun()

    page = st.session_state["active_page"]
    if page == "Home / Overview":
        render_home(on_start_monitoring=_go_live)
    elif page == "Live Driver Monitoring":
        render_live_monitor()
    elif page == "Drowsiness Analytics":
        render_drowsiness_analytics()
    elif page == "Distraction Analytics":
        render_distraction_analytics()
    elif page == "Model Performance":
        render_model_performance()
    elif page == "Session Report":
        render_session_report()
    elif page == "Settings":
        render_settings()


if __name__ == "__main__":
    main()
