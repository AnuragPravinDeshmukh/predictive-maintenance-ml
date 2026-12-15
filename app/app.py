"""Main entry point for the Predictive Maintenance Streamlit application."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components import (  # noqa: E402
    COLOR_BORDER,
    COLOR_MUTED,
    COLOR_NORMAL_BG,
    COLOR_NORMAL_TEXT,
    LOGO_SVG,
    inject_custom_css,
    render_html,
)
from app.dashboard import (  # noqa: E402
    render_about_project_page,
    render_dashboard_page,
    render_machine_prediction_page,
    render_sensor_analysis_page,
)
from app.prediction import ModelBundle, load_model_bundle  # noqa: E402

NAV_OPTIONS = [
    "Dashboard",
    "Machine Prediction",
    "Sensor Analysis",
    "About Project",
]


@st.cache_resource(show_spinner="Loading predictive maintenance model...")
def get_model_bundle() -> ModelBundle:
    """Load and cache the saved preprocessing/XGBoost pipeline and threshold."""
    return load_model_bundle()


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys once per session."""
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []
    if "latest_prediction" not in st.session_state:
        st.session_state["latest_prediction"] = None
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Dashboard"


def main() -> None:
    """Configure and render the Predictive Maintenance web application."""
    st.set_page_config(
        page_title="Predictive Maintenance",
        page_icon="⚙️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()
    _init_session_state()

    with st.sidebar:
        render_html(
            f"""
            <div class="pm-brand">
                {LOGO_SVG}
                <div>
                    <div class="pm-brand-title">Predictive Maintenance</div>
                    <div class="pm-brand-sub">Industrial Health Monitor</div>
                </div>
            </div>
            """
        )

        selected_page = st.radio(
            "Navigation",
            options=NAV_OPTIONS,
            index=NAV_OPTIONS.index(st.session_state["nav_page"]),
            label_visibility="collapsed",
        )
        if selected_page != st.session_state["nav_page"]:
            st.session_state["nav_page"] = selected_page

    try:
        bundle = get_model_bundle()
    except Exception as exc:
        st.error(
            "Unable to load the saved model pipeline or threshold file. "
            "Please verify that `models/predictive_maintenance_xgboost.pkl` and "
            "`models/best_threshold.pkl` exist and are readable.\n\n"
            f"Details: {exc}"
        )
        st.stop()

    with st.sidebar:
        render_html("<div style='height: 1rem;'></div>")
        render_html(
            f"""
            <div style="background:{COLOR_NORMAL_BG}; border:1px solid #9FD8B0; border-radius:10px; padding:0.75rem 0.85rem; font-size:0.82rem; color:{COLOR_NORMAL_TEXT};">
                <div style="font-weight:700; margin-bottom:2px;">● Model Ready</div>
                <div>XGBoost Pipeline Loaded</div>
                <div>Threshold: <strong>{bundle.threshold:.2f}</strong></div>
            </div>
            <div style="margin-top:0.75rem; border-top:1px solid {COLOR_BORDER}; padding-top:0.65rem; font-size:0.76rem; color:{COLOR_MUTED};">
                Session history: {len(st.session_state['prediction_history'])} record(s)
            </div>
            """
        )

    history = st.session_state["prediction_history"]
    active_page = st.session_state["nav_page"]

    if active_page == "Dashboard":
        render_dashboard_page(bundle, history)
    elif active_page == "Machine Prediction":
        render_machine_prediction_page(bundle, history)
    elif active_page == "Sensor Analysis":
        render_sensor_analysis_page(bundle, history)
    elif active_page == "About Project":
        render_about_project_page(bundle)


if __name__ == "__main__":
    main()
