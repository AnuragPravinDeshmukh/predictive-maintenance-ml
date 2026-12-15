"""Reusable light-industrial UI components and Plotly visualizations."""

from __future__ import annotations

from html import escape
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.prediction import (
    NUMERIC_FEATURE_COLUMNS,
    SENSOR_SPECS,
    PredictionResult,
)

# Color palette constants (Light Industrial Technology Theme)
COLOR_BG = "#F3F6F8"
COLOR_CARD = "#FFFFFF"
COLOR_PRIMARY = "#2878B5"
COLOR_SECONDARY = "#6C91A8"
COLOR_ACCENT = "#20A39E"
COLOR_TEXT = "#273746"
COLOR_MUTED = "#718096"
COLOR_BORDER = "#E2E8F0"

COLOR_NORMAL_BG = "#DFF3E4"
COLOR_NORMAL_TEXT = "#185C37"
COLOR_NORMAL_BORDER = "#9FD8B0"

COLOR_WARN_BG = "#FFF0CC"
COLOR_WARN_TEXT = "#855800"
COLOR_WARN_BORDER = "#F0CA75"

COLOR_FAIL_BG = "#FCE3E3"
COLOR_FAIL_TEXT = "#9B1C1C"
COLOR_FAIL_BORDER = "#F3B0B0"

LOGO_SVG = (
    '<svg width="38" height="38" viewBox="0 0 40 40" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;" aria-hidden="true">'
    '<rect width="40" height="40" rx="10" fill="#2878B5"/>'
    '<circle cx="20" cy="20" r="9.5" stroke="#FFFFFF" stroke-width="2.2" stroke-dasharray="4 2.5"/>'
    '<circle cx="20" cy="20" r="4.5" fill="#20A39E" stroke="#FFFFFF" stroke-width="1.8"/>'
    '<path d="M20 5V9M20 31V35M5 20H9M31 20H35" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round"/>'
    "</svg>"
)


def render_html(html: str) -> None:
    """Render HTML via st.markdown without accidental Markdown indented code blocks."""
    cleaned = "\n".join(line.lstrip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_custom_css() -> None:
    """Inject clean, responsive light-industrial CSS styles."""
    render_html(
        f"""
        <style>
        /* App Canvas & Typography */
        .stApp {{
            background-color: {COLOR_BG};
            color: {COLOR_TEXT};
        }}

        [data-testid="stSidebar"] {{
            background-color: {COLOR_CARD};
            border-right: 1px solid {COLOR_BORDER};
        }}

        [data-testid="stSidebar"] * {{
            color: {COLOR_TEXT};
        }}

        [data-testid="stSidebar"] [data-testid="stRadio"] > div {{
            gap: 0.35rem;
        }}

        [data-testid="stSidebar"] [data-testid="stRadio"] label {{
            padding: 0.45rem 0.65rem;
            border-radius: 8px;
            transition: background-color 0.15s ease;
        }}

        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
            background-color: {COLOR_BG};
        }}

        .block-container {{
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }}

        /* Native bordered containers & forms styled as industrial cards */
        [data-testid="stForm"],
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {COLOR_CARD};
            border: 1px solid {COLOR_BORDER};
            border-radius: 12px;
            box-shadow: 0 2px 6px rgba(39, 55, 70, 0.05);
        }}

        [data-testid="stForm"] {{
            padding: 1.25rem 1.35rem;
        }}

        [data-testid="stPlotlyChart"] {{
            background-color: {COLOR_CARD};
            border: 1px solid {COLOR_BORDER};
            border-radius: 12px;
            padding: 0.4rem 0.5rem;
            box-shadow: 0 2px 6px rgba(39, 55, 70, 0.05);
        }}

        /* Sidebar Branding */
        .pm-brand {{
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 0.25rem 0.2rem 0.95rem 0.2rem;
            border-bottom: 1px solid {COLOR_BORDER};
            margin-bottom: 0.85rem;
        }}
        .pm-brand-title {{
            font-size: 1.04rem;
            font-weight: 700;
            color: {COLOR_TEXT};
            line-height: 1.25;
        }}
        .pm-brand-sub {{
            font-size: 0.76rem;
            color: {COLOR_MUTED};
            margin-top: 2px;
        }}

        /* Page Header */
        .pm-page-header {{
            margin-bottom: 1.35rem;
        }}
        .pm-page-title {{
            font-size: 1.85rem;
            font-weight: 700;
            color: {COLOR_TEXT};
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.015em;
            line-height: 1.2;
        }}
        .pm-page-subtitle {{
            font-size: 1rem;
            color: {COLOR_MUTED};
            margin: 0;
            line-height: 1.5;
        }}

        /* Industrial Cards */
        .pm-card {{
            background-color: {COLOR_CARD};
            border: 1px solid {COLOR_BORDER};
            border-radius: 12px;
            padding: 1.2rem 1.3rem;
            box-shadow: 0 2px 6px rgba(39, 55, 70, 0.05);
            transition: border-color 0.15s ease, box-shadow 0.15s ease;
        }}
        .pm-card:hover {{
            border-color: #CBD5E1;
            box-shadow: 0 4px 10px rgba(39, 55, 70, 0.07);
        }}

        /* KPI Cards */
        .pm-kpi-card {{
            background-color: {COLOR_CARD};
            border: 1px solid {COLOR_BORDER};
            border-radius: 12px;
            padding: 1.1rem 1.15rem;
            box-shadow: 0 2px 6px rgba(39, 55, 70, 0.05);
            min-height: 148px;
            display: flex;
            flex-direction: column;
            justify-content: flex-start;
            transition: border-color 0.15s ease, transform 0.15s ease;
        }}
        .pm-kpi-card:hover {{
            border-color: {COLOR_PRIMARY};
            transform: translateY(-1px);
        }}
        .pm-kpi-header {{
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 8px;
            min-height: 36px;
        }}
        .pm-kpi-label {{
            font-size: 0.79rem;
            font-weight: 700;
            color: {COLOR_MUTED};
            text-transform: uppercase;
            letter-spacing: 0.03em;
            line-height: 1.3;
        }}
        .pm-kpi-badge {{
            width: 32px;
            height: 32px;
            border-radius: 8px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 0.95rem;
            font-weight: 700;
            flex-shrink: 0;
        }}
        .pm-kpi-value {{
            font-size: 1.85rem;
            font-weight: 700;
            color: {COLOR_TEXT};
            margin: 0.45rem 0 0.35rem 0;
            line-height: 1.15;
        }}
        .pm-kpi-caption {{
            font-size: 0.78rem;
            color: {COLOR_MUTED};
            line-height: 1.38;
        }}

        /* Section Group Headers inside Form */
        .pm-group-header {{
            font-size: 0.96rem;
            font-weight: 700;
            color: {COLOR_PRIMARY};
            border-left: 3px solid {COLOR_PRIMARY};
            padding-left: 0.6rem;
            margin: 0.25rem 0 0.75rem 0;
        }}

        /* Prediction Result Banners */
        .pm-status-banner {{
            border-radius: 12px;
            padding: 1.2rem 1.35rem;
            border: 1px solid;
            margin-bottom: 1rem;
        }}
        .pm-status-normal {{
            background-color: {COLOR_NORMAL_BG};
            border-color: {COLOR_NORMAL_BORDER};
            color: {COLOR_NORMAL_TEXT};
        }}
        .pm-status-failure {{
            background-color: {COLOR_FAIL_BG};
            border-color: {COLOR_FAIL_BORDER};
            color: {COLOR_FAIL_TEXT};
        }}
        .pm-status-warning {{
            background-color: {COLOR_WARN_BG};
            border-color: {COLOR_WARN_BORDER};
            color: {COLOR_WARN_TEXT};
        }}
        .pm-status-title {{
            font-size: 1.28rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
        }}
        .pm-status-rec {{
            font-size: 0.96rem;
            margin: 0;
            line-height: 1.5;
        }}

        /* Empty State */
        .pm-empty-state {{
            background-color: {COLOR_CARD};
            border: 1px dashed #CBD5E1;
            border-radius: 12px;
            padding: 2rem 1.5rem;
            text-align: center;
            color: {COLOR_MUTED};
            margin-top: 0.25rem;
        }}
        .pm-empty-title {{
            font-size: 1.08rem;
            font-weight: 600;
            color: {COLOR_TEXT};
            margin-bottom: 0.35rem;
        }}

        /* Disclaimer Box */
        .pm-disclaimer {{
            background-color: #F8FAFC;
            border: 1px solid {COLOR_BORDER};
            border-radius: 10px;
            padding: 0.85rem 1rem;
            font-size: 0.85rem;
            color: {COLOR_MUTED};
            line-height: 1.5;
            margin-top: 0.85rem;
        }}

        /* Button Polish */
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"],
        .stFormSubmitButton > button {{
            background-color: {COLOR_PRIMARY};
            color: #FFFFFF;
            border: 1px solid {COLOR_PRIMARY};
            border-radius: 8px;
            font-weight: 600;
            padding: 0.55rem 1.1rem;
            transition: background-color 0.15s ease, box-shadow 0.15s ease;
        }}
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button:hover {{
            background-color: #1F6296;
            border-color: #1F6296;
            box-shadow: 0 2px 6px rgba(40, 120, 181, 0.22);
        }}

        /* Responsive adjustments for tablet/mobile */
        @media (max-width: 768px) {{
            .block-container {{
                padding-top: 1rem;
                padding-left: 0.9rem;
                padding-right: 0.9rem;
            }}
            .pm-page-title {{
                font-size: 1.45rem;
            }}
            .pm-kpi-card {{
                min-height: auto;
            }}
            .pm-kpi-value {{
                font-size: 1.55rem;
            }}
        }}
        </style>
        """
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a clean, consistent page heading and subtitle."""
    render_html(
        f"""
        <div class="pm-page-header">
            <h1 class="pm-page-title">{escape(title)}</h1>
            <p class="pm-page-subtitle">{escape(subtitle)}</p>
        </div>
        """
    )


def render_kpi_card(
    label: str,
    value: str,
    caption: str,
    icon: str,
    badge_bg: str = "#EBF4FA",
    badge_fg: str = COLOR_PRIMARY,
) -> None:
    """Render a single light-industrial KPI card."""
    render_html(
        f"""
        <div class="pm-kpi-card">
            <div class="pm-kpi-header">
                <span class="pm-kpi-label">{escape(label)}</span>
                <span class="pm-kpi-badge" style="background-color:{badge_bg}; color:{badge_fg};">{icon}</span>
            </div>
            <div class="pm-kpi-value">{escape(value)}</div>
            <div class="pm-kpi-caption">{escape(caption)}</div>
        </div>
        """
    )


def build_probability_gauge(probability: float, threshold: float) -> go.Figure:
    """Create a light-themed Plotly gauge visualizing failure probability against the 0.45 threshold."""
    pct = probability * 100.0
    threshold_pct = threshold * 100.0
    bar_color = COLOR_FAIL_TEXT if probability >= threshold else COLOR_ACCENT

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "valueformat": ".2f", "font": {"size": 30, "color": COLOR_TEXT}},
            title={
                "text": f"Failure Probability (Threshold: {threshold_pct:.0f}%)",
                "font": {"size": 14, "color": COLOR_MUTED},
            },
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": COLOR_SECONDARY},
                "bar": {"color": bar_color, "thickness": 0.34},
                "bgcolor": "#F8FAFC",
                "borderwidth": 1,
                "bordercolor": COLOR_BORDER,
                "steps": [
                    {"range": [0, threshold_pct], "color": COLOR_NORMAL_BG},
                    {"range": [threshold_pct, 100], "color": COLOR_FAIL_BG},
                ],
                "threshold": {
                    "line": {"color": COLOR_TEXT, "width": 3},
                    "thickness": 0.8,
                    "value": threshold_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=20, r=20, t=42, b=10),
        paper_bgcolor=COLOR_CARD,
        font={"family": "sans-serif", "color": COLOR_TEXT},
    )
    return fig


def render_prediction_result_card(result: PredictionResult) -> None:
    """Render machine status, failure probability gauge/bar, recommendation, and disclaimer."""
    is_failure = result.predicted_class == 1
    banner_cls = "pm-status-failure" if is_failure else "pm-status-normal"
    status_icon = "⚠" if is_failure else "✓"
    prob_pct = result.failure_probability * 100.0
    thresh_pct = result.threshold * 100.0

    render_html(
        f"""
        <div class="pm-status-banner {banner_cls}">
            <div class="pm-status-title">{status_icon} {escape(result.status_label)}</div>
            <p class="pm-status-rec"><strong>Maintenance Recommendation:</strong> {escape(result.recommendation)}</p>
        </div>
        """
    )

    col_left, col_right = st.columns([1.15, 1.0], gap="medium")

    with col_left:
        with st.container(border=True):
            st.markdown(f"**Failure Probability:** `{prob_pct:.2f}%`")
            st.progress(min(max(result.failure_probability, 0.0), 1.0))
            st.caption(
                f"Classification rule: `probability ({result.failure_probability:.4f}) "
                f"{'>=' if is_failure else '<'} threshold ({result.threshold:.2f})` → "
                f"Predicted Class **{result.predicted_class}**"
            )
            render_html(
                f"""
                <div style="display:grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap:10px; margin-top:0.65rem;">
                    <div style="background:#F8FAFC; border:1px solid {COLOR_BORDER}; border-radius:8px; padding:0.65rem 0.75rem;">
                        <div style="font-size:0.75rem; color:{COLOR_MUTED};">Machine Type</div>
                        <div style="font-size:1.05rem; font-weight:700; color:{COLOR_TEXT};">{escape(str(result.inputs['Type']))}</div>
                    </div>
                    <div style="background:#F8FAFC; border:1px solid {COLOR_BORDER}; border-radius:8px; padding:0.65rem 0.75rem;">
                        <div style="font-size:0.75rem; color:{COLOR_MUTED};">Decision Threshold</div>
                        <div style="font-size:1.05rem; font-weight:700; color:{COLOR_TEXT};">{thresh_pct:.0f}% ({result.threshold:.2f})</div>
                    </div>
                </div>
                """
            )

    with col_right:
        fig = build_probability_gauge(result.failure_probability, result.threshold)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    if result.warnings:
        warning_items = "".join(f"<li>{escape(w)}</li>" for w in result.warnings)
        render_html(
            f"""
            <div class="pm-status-banner pm-status-warning" style="margin-top:0.75rem;">
                <div style="font-weight:700; margin-bottom:0.25rem;">Input Range Advisory</div>
                <ul style="margin:0; padding-left:1.2rem;">{warning_items}</ul>
            </div>
            """
        )

    render_html(
        """
        <div class="pm-disclaimer">
            <strong>Model Interpretation Notice:</strong> This output is a statistical prediction generated by
            the saved XGBoost pipeline from your entered sensor readings. It is intended to support
            preventive inspection planning and is not a guaranteed mechanical failure diagnosis.
        </div>
        """
    )


def build_sensor_gauge(sensor_key: str, value: float) -> go.Figure:
    """Create a light-industrial gauge chart for an individual numeric sensor reading."""
    spec = SENSOR_SPECS[sensor_key]
    low = float(spec["typical_min"])
    high = float(spec["typical_max"])
    axis_min = max(0.0, low - (high - low) * 0.25) if sensor_key != "Air temperature" else min(285.0, value - 5.0)
    axis_max = max(high + (high - low) * 0.25, value * 1.05 if value > 0 else high)
    if sensor_key in ("Air temperature", "Process temperature"):
        axis_min = min(290.0, value - 2.0)
        axis_max = max(320.0, value + 2.0)

    in_typical = low <= value <= high
    bar_color = COLOR_PRIMARY if in_typical else "#D97706"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": f" {spec['unit']}", "font": {"size": 21, "color": COLOR_TEXT}},
            title={"text": f"{spec['label']} ({spec['unit']})", "font": {"size": 13, "color": COLOR_TEXT}},
            gauge={
                "axis": {"range": [axis_min, axis_max], "tickcolor": COLOR_SECONDARY},
                "bar": {"color": bar_color, "thickness": 0.35},
                "bgcolor": "#F8FAFC",
                "borderwidth": 1,
                "bordercolor": COLOR_BORDER,
                "steps": [
                    {"range": [axis_min, low], "color": COLOR_WARN_BG},
                    {"range": [low, high], "color": COLOR_NORMAL_BG},
                    {"range": [high, axis_max], "color": COLOR_WARN_BG},
                ],
            },
        )
    )
    fig.update_layout(
        height=205,
        margin=dict(l=18, r=18, t=42, b=10),
        paper_bgcolor=COLOR_CARD,
        font={"family": "sans-serif", "color": COLOR_TEXT},
    )
    return fig


def build_zscore_comparison_chart(
    readings: dict[str, Any],
    scaler_stats: dict[str, tuple[float, float]],
) -> go.Figure:
    """Plot standardized deviation (z-score) of entered readings against the fitted scaler baseline."""
    labels: list[str] = []
    z_scores: list[float] = []
    hover_texts: list[str] = []
    colors: list[str] = []

    for col in NUMERIC_FEATURE_COLUMNS:
        spec = SENSOR_SPECS[col]
        val = float(readings[col])
        mean_val, std_val = scaler_stats.get(col, (val, 1.0))
        z = (val - mean_val) / std_val if std_val > 0 else 0.0
        labels.append(f"{spec['label']} ({spec['unit']})")
        z_scores.append(z)
        hover_texts.append(
            f"{spec['label']}: {val:.2f} {spec['unit']}<br>"
            f"Baseline Mean: {mean_val:.2f} {spec['unit']}<br>"
            f"Std Dev Offset: {z:+.2f}σ"
        )
        colors.append("#C53030" if abs(z) >= 2.0 else (COLOR_PRIMARY if abs(z) < 1.5 else "#D97706"))

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=z_scores,
            orientation="h",
            marker_color=colors,
            text=[f"{z:+.2f}σ" for z in z_scores],
            textposition="outside",
            hovertext=hover_texts,
            hoverinfo="text",
        )
    )
    fig.add_vline(x=0, line_width=1.5, line_color=COLOR_TEXT)
    fig.add_vrect(x0=-1.5, x1=1.5, fillcolor=COLOR_NORMAL_BG, opacity=0.35, line_width=0)
    fig.update_layout(
        title="Sensor Deviation vs. Training Baseline (Standard Deviations)",
        xaxis_title="Standard Deviations from Training Mean (σ)",
        height=330,
        margin=dict(l=20, r=40, t=48, b=35),
        paper_bgcolor=COLOR_CARD,
        plot_bgcolor=COLOR_CARD,
        font={"family": "sans-serif", "color": COLOR_TEXT},
        xaxis=dict(gridcolor=COLOR_BORDER, zeroline=False),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def build_history_status_chart(history_df: pd.DataFrame) -> go.Figure:
    """Create a light-themed bar chart summarizing Normal vs Failure Alert counts."""
    counts = history_df["Predicted Status"].value_counts()
    normal_count = int(counts.get("Machine Operating Normally", 0))
    failure_count = int(counts.get("Potential Machine Failure Detected", 0))

    fig = go.Figure(
        go.Bar(
            x=["Normal", "Failure Alert"],
            y=[normal_count, failure_count],
            marker_color=[COLOR_ACCENT, "#C53030"],
            text=[normal_count, failure_count],
            textposition="auto",
            width=[0.45, 0.45],
        )
    )
    fig.update_layout(
        title="Session Predictions by Status",
        yaxis_title="Count",
        height=270,
        margin=dict(l=20, r=20, t=45, b=30),
        paper_bgcolor=COLOR_CARD,
        plot_bgcolor=COLOR_CARD,
        font={"family": "sans-serif", "color": COLOR_TEXT},
        yaxis=dict(gridcolor=COLOR_BORDER, dtick=1, rangemode="tozero"),
    )
    return fig


def render_prediction_history_section(
    history: list[dict[str, Any]],
    key_prefix: str = "main",
) -> None:
    """Render searchable, filterable session prediction history with CSV export and safe clear."""
    st.subheader("Prediction History (Current Session)")
    st.caption(
        "Prediction records are stored in your active browser session only and are not persisted to an external database."
    )

    if not history:
        render_html(
            """
            <div class="pm-empty-state">
                <div class="pm-empty-title">No Predictions Recorded Yet</div>
                <div>Submit sensor readings in <strong>Machine Prediction</strong> to populate your session history.</div>
            </div>
            """
        )
        return

    df = pd.DataFrame(history)

    filter_col1, filter_col2, filter_col3 = st.columns([1.4, 1.0, 1.0], gap="small")
    with filter_col1:
        search_query = st.text_input(
            "Search History",
            placeholder="Search timestamp, type, or status...",
            key=f"{key_prefix}_history_search",
        )
    with filter_col2:
        status_filter = st.selectbox(
            "Filter by Status",
            options=["All", "Machine Operating Normally", "Potential Machine Failure Detected"],
            key=f"{key_prefix}_history_status",
        )
    with filter_col3:
        type_filter = st.selectbox(
            "Filter by Machine Type",
            options=["All", "L", "M", "H"],
            key=f"{key_prefix}_history_type",
        )

    filtered_df = df.copy()
    if status_filter != "All":
        filtered_df = filtered_df[filtered_df["Predicted Status"] == status_filter]
    if type_filter != "All":
        filtered_df = filtered_df[filtered_df["Machine Type"] == type_filter]
    if search_query.strip():
        q = search_query.strip().lower()
        mask = filtered_df.astype(str).apply(lambda col: col.str.lower().str.contains(q, regex=False)).any(axis=1)
        filtered_df = filtered_df[mask]

    st.caption(f"Showing **{len(filtered_df)}** of **{len(df)}** session predictions.")

    display_df = filtered_df.copy()
    display_df["Failure Probability"] = display_df["Failure Probability (%)"].map(lambda v: f"{float(v):.2f}%")
    display_cols = [
        "Prediction Date & Time",
        "Machine Type",
        "Air Temperature (K)",
        "Process Temperature (K)",
        "Rotational Speed (RPM)",
        "Torque (Nm)",
        "Tool Wear (min)",
        "Failure Probability",
        "Predicted Status",
    ]
    st.dataframe(display_df[display_cols], width="stretch", hide_index=True)

    action_col1, action_col2, _ = st.columns([1.2, 1.5, 2.3], gap="small")
    with action_col1:
        csv_bytes = filtered_df[
            [
                "Prediction Date & Time",
                "Machine Type",
                "Air Temperature (K)",
                "Process Temperature (K)",
                "Rotational Speed (RPM)",
                "Torque (Nm)",
                "Tool Wear (min)",
                "Failure Probability (%)",
                "Predicted Status",
            ]
        ].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download CSV",
            data=csv_bytes,
            file_name="predictive_maintenance_history.csv",
            mime="text/csv",
            width="stretch",
            key=f"{key_prefix}_download_csv",
        )

    confirm_key = f"{key_prefix}_confirm_clear"
    with action_col2:
        if not st.session_state.get(confirm_key, False):
            if st.button("Clear History", width="stretch", key=f"{key_prefix}_clear_btn"):
                st.session_state[confirm_key] = True
                st.rerun()
        else:
            st.warning("Clear all session predictions?")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Confirm Clear", type="primary", width="stretch", key=f"{key_prefix}_confirm_yes"):
                    st.session_state["prediction_history"] = []
                    st.session_state["latest_prediction"] = None
                    st.session_state[confirm_key] = False
                    st.rerun()
            with c2:
                if st.button("Cancel", width="stretch", key=f"{key_prefix}_confirm_no"):
                    st.session_state[confirm_key] = False
                    st.rerun()
