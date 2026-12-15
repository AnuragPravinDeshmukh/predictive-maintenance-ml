"""Page renderers for the Predictive Maintenance Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import (
    COLOR_ACCENT,
    COLOR_BORDER,
    COLOR_CARD,
    COLOR_FAIL_TEXT,
    COLOR_MUTED,
    COLOR_PRIMARY,
    COLOR_TEXT,
    build_history_status_chart,
    build_sensor_gauge,
    build_zscore_comparison_chart,
    render_html,
    render_kpi_card,
    render_page_header,
    render_prediction_history_section,
    render_prediction_result_card,
)
from app.prediction import (
    FEATURE_COLUMNS,
    HISTORICAL_TEST_ACCURACY,
    MACHINE_TYPE_LABELS,
    NUMERIC_FEATURE_COLUMNS,
    SENSOR_SPECS,
    VALID_MACHINE_TYPES,
    ModelBundle,
    PredictionResult,
    predict_machine_health,
)


def _history_to_dataframe(history: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert session prediction history records into a DataFrame."""
    return pd.DataFrame(history)


def _record_from_result(result: PredictionResult) -> dict[str, Any]:
    """Serialize a PredictionResult into a flat session-history table row."""
    return {
        "Prediction Date & Time": result.timestamp,
        "Machine Type": result.inputs["Type"],
        "Air Temperature (K)": round(float(result.inputs["Air temperature"]), 2),
        "Process Temperature (K)": round(float(result.inputs["Process temperature"]), 2),
        "Rotational Speed (RPM)": round(float(result.inputs["Rotational speed"]), 2),
        "Torque (Nm)": round(float(result.inputs["Torque"]), 2),
        "Tool Wear (min)": round(float(result.inputs["Tool wear"]), 2),
        "Failure Probability (%)": round(result.failure_probability * 100.0, 2),
        "Predicted Class": result.predicted_class,
        "Predicted Status": result.status_label,
    }


def render_dashboard_page(bundle: ModelBundle, history: list[dict[str, Any]]) -> None:
    """Render the main Predictive Maintenance Dashboard overview."""
    render_page_header(
        "Predictive Maintenance Dashboard",
        "Monitor machine health, analyse sensor readings, and identify potential failures before they occur.",
    )

    total_predictions = len(history)
    normal_predictions = sum(1 for row in history if row["Predicted Class"] == 0)
    failure_alerts = sum(1 for row in history if row["Predicted Class"] == 1)

    kpi_cols = st.columns(4, gap="medium")
    with kpi_cols[0]:
        render_kpi_card(
            label="Total Predictions",
            value=str(total_predictions),
            caption="Predictions run in this session",
            icon="📊",
            badge_bg="#EBF4FA",
            badge_fg=COLOR_PRIMARY,
        )
    with kpi_cols[1]:
        render_kpi_card(
            label="Normal Predictions",
            value=str(normal_predictions),
            caption="Operating within normal parameters",
            icon="✓",
            badge_bg="#DFF3E4",
            badge_fg="#185C37",
        )
    with kpi_cols[2]:
        render_kpi_card(
            label="Failure Alerts",
            value=str(failure_alerts),
            caption=f"Flagged at ≥ {bundle.threshold * 100:.0f}% probability",
            icon="⚠",
            badge_bg="#FCE3E3",
            badge_fg="#9B1C1C",
        )
    with kpi_cols[3]:
        render_kpi_card(
            label="Model Accuracy",
            value=f"{HISTORICAL_TEST_ACCURACY:.2f}%",
            caption="Historical test accuracy (not live operational accuracy)",
            icon="🎯",
            badge_bg="#E6F7F6",
            badge_fg=COLOR_ACCENT,
        )

    render_html("<div style='height: 1.15rem;'></div>")

    if not history:
        render_html(
            """
            <div class="pm-empty-state">
                <div class="pm-empty-title">No Live Session Predictions Yet</div>
                <div>
                    All operational counters start at zero until you run your first machine health check.
                    No simulated industrial telemetry is displayed.
                </div>
            </div>
            """
        )
        c_left, c_mid, c_right = st.columns([1.6, 1.3, 1.6])
        with c_mid:
            render_html("<div style='height: 0.65rem;'></div>")
            if st.button("Go to Machine Prediction", type="primary", width="stretch"):
                st.session_state["nav_page"] = "Machine Prediction"
                st.rerun()
        return

    df = _history_to_dataframe(history)
    chart_col1, chart_col2 = st.columns([1.0, 1.45], gap="medium")

    with chart_col1:
        st.plotly_chart(
            build_history_status_chart(df),
            width="stretch",
            config={"displayModeBar": False},
        )

    with chart_col2:
        ordered_df = df.iloc[::-1].reset_index(drop=True)
        check_numbers = [f"#{i + 1}" for i in range(len(ordered_df))]
        point_colors = [
            COLOR_FAIL_TEXT if c == 1 else COLOR_ACCENT for c in ordered_df["Predicted Class"]
        ]
        fig = go.Figure(
            go.Scatter(
                x=check_numbers,
                y=ordered_df["Failure Probability (%)"],
                mode="lines+markers",
                line=dict(color=COLOR_PRIMARY, width=2.5),
                marker=dict(size=10, color=point_colors, line=dict(color=COLOR_CARD, width=1.5)),
                hovertemplate=(
                    "Check %{x}<br>"
                    "Time: %{customdata[0]}<br>"
                    "Type: %{customdata[1]}<br>"
                    "Failure Prob: %{y:.2f}%<extra></extra>"
                ),
                customdata=ordered_df[["Prediction Date & Time", "Machine Type"]].values,
            )
        )
        fig.add_hline(
            y=bundle.threshold * 100.0,
            line_dash="dash",
            line_color="#9B1C1C",
            annotation_text=f"Threshold ({bundle.threshold * 100:.0f}%)",
            annotation_position="top right",
        )
        fig.update_layout(
            title="Recorded Session Failure Probabilities",
            xaxis_title="Session Prediction Sequence",
            yaxis_title="Failure Probability (%)",
            yaxis=dict(range=[0, 105], gridcolor=COLOR_BORDER),
            xaxis=dict(gridcolor=COLOR_BORDER),
            height=270,
            margin=dict(l=20, r=20, t=45, b=30),
            paper_bgcolor=COLOR_CARD,
            plot_bgcolor=COLOR_CARD,
            font={"family": "sans-serif", "color": COLOR_TEXT},
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    render_html("<div style='height: 0.75rem;'></div>")
    render_prediction_history_section(history, key_prefix="dash")


def render_machine_prediction_page(bundle: ModelBundle, history: list[dict[str, Any]]) -> None:
    """Render the 6-feature Machine Prediction input form, results, and session history."""
    render_page_header(
        "Machine Prediction",
        "Enter current machine sensor readings to predict failure risk using the trained XGBoost pipeline.",
    )

    with st.form("machine_prediction_form", clear_on_submit=False):
        render_html('<div class="pm-group-header">1. Machine Information</div>')
        info_col1, info_col2 = st.columns([1.15, 1.85], gap="medium")
        with info_col1:
            machine_type = st.selectbox(
                "Type",
                options=list(VALID_MACHINE_TYPES),
                index=1,
                format_func=lambda opt: MACHINE_TYPE_LABELS[opt],
                help="Product quality variant of the machine (L = Low, M = Medium, H = High).",
            )
        with info_col2:
            render_html(
                f"""
                <div style="background:#F8FAFC; border:1px solid {COLOR_BORDER}; border-radius:8px; padding:0.55rem 0.9rem; font-size:0.85rem; color:{COLOR_MUTED}; margin-top:1.72rem; line-height:1.45;">
                    Select the machine quality classification (<strong>L</strong>, <strong>M</strong>, or <strong>H</strong>)
                    and provide all five live sensor measurements below.
                </div>
                """
            )

        render_html('<div class="pm-group-header" style="margin-top:0.95rem;">2. Temperature Readings</div>')
        temp_col1, temp_col2 = st.columns(2, gap="medium")
        with temp_col1:
            air_spec = SENSOR_SPECS["Air temperature"]
            air_temp = st.number_input(
                "Air Temperature (K)",
                min_value=0.0,
                max_value=600.0,
                value=float(air_spec["default"]),
                step=float(air_spec["step"]),
                format="%.2f",
                help=air_spec["description"],
            )
        with temp_col2:
            proc_spec = SENSOR_SPECS["Process temperature"]
            process_temp = st.number_input(
                "Process Temperature (K)",
                min_value=0.0,
                max_value=600.0,
                value=float(proc_spec["default"]),
                step=float(proc_spec["step"]),
                format="%.2f",
                help=proc_spec["description"],
            )

        render_html('<div class="pm-group-header" style="margin-top:0.95rem;">3. Mechanical Readings</div>')
        mech_col1, mech_col2, mech_col3 = st.columns(3, gap="medium")
        with mech_col1:
            rpm_spec = SENSOR_SPECS["Rotational speed"]
            rotational_speed = st.number_input(
                "Rotational Speed (RPM)",
                min_value=0.0,
                max_value=15000.0,
                value=float(rpm_spec["default"]),
                step=float(rpm_spec["step"]),
                format="%.1f",
                help=rpm_spec["description"],
            )
        with mech_col2:
            torque_spec = SENSOR_SPECS["Torque"]
            torque = st.number_input(
                "Torque (Nm)",
                min_value=0.0,
                max_value=1000.0,
                value=float(torque_spec["default"]),
                step=float(torque_spec["step"]),
                format="%.2f",
                help=torque_spec["description"],
            )
        with mech_col3:
            wear_spec = SENSOR_SPECS["Tool wear"]
            tool_wear = st.number_input(
                "Tool Wear (minutes)",
                min_value=0.0,
                max_value=2000.0,
                value=float(wear_spec["default"]),
                step=float(wear_spec["step"]),
                format="%.1f",
                help=wear_spec["description"],
            )

        render_html("<div style='height: 0.45rem;'></div>")
        submitted = st.form_submit_button("Predict Machine Health", type="primary", width="stretch")

    if submitted:
        raw_inputs = {
            "Type": machine_type,
            "Air temperature": air_temp,
            "Process temperature": process_temp,
            "Rotational speed": rotational_speed,
            "Torque": torque,
            "Tool wear": tool_wear,
        }
        try:
            with st.spinner("Evaluating sensor readings with the saved ML pipeline..."):
                result = predict_machine_health(raw_inputs, bundle)
            st.session_state["latest_prediction"] = result
            # Prepend newest prediction so the history table displays recent checks first
            st.session_state["prediction_history"].insert(0, _record_from_result(result))
            history = st.session_state["prediction_history"]
        except ValueError as err:
            st.error(f"Invalid sensor input: {err}")
        except Exception as err:
            st.error(f"Prediction could not be completed: {err}")

    latest_result: PredictionResult | None = st.session_state.get("latest_prediction")
    if latest_result is not None:
        render_html("<div style='height: 0.75rem;'></div>")
        st.subheader("Prediction Results")
        render_prediction_result_card(latest_result)

    render_html("<div style='height: 1rem;'></div>")
    render_prediction_history_section(history, key_prefix="pred")


def render_sensor_analysis_page(bundle: ModelBundle, history: list[dict[str, Any]]) -> None:
    """Render interactive Plotly sensor gauges and comparisons using real session readings."""
    render_page_header(
        "Sensor Analysis",
        "Explore your entered sensor readings, baseline deviations, and recorded session checks.",
    )

    if not history:
        render_html(
            """
            <div class="pm-empty-state">
                <div class="pm-empty-title">No Sensor Readings Available Yet</div>
                <div>
                    Run at least one prediction in <strong>Machine Prediction</strong> to inspect interactive
                    sensor gauges and comparison charts based on your actual inputs.
                </div>
            </div>
            """
        )
        c_left, c_mid, c_right = st.columns([1.6, 1.3, 1.6])
        with c_mid:
            render_html("<div style='height: 0.65rem;'></div>")
            if st.button("Go to Machine Prediction", type="primary", width="stretch", key="sa_go_pred"):
                st.session_state["nav_page"] = "Machine Prediction"
                st.rerun()
        return

    record_labels = [
        f"{row['Prediction Date & Time']} — Type {row['Machine Type']} ({row['Failure Probability (%)']:.2f}%)"
        for row in history
    ]
    selected_idx = st.selectbox(
        "Inspect Recorded Reading",
        options=list(range(len(history))),
        format_func=lambda idx: record_labels[idx],
        help="Select any prediction recorded during this session to inspect its sensor values.",
    )
    selected_row = history[selected_idx]

    readings = {
        "Air temperature": selected_row["Air Temperature (K)"],
        "Process temperature": selected_row["Process Temperature (K)"],
        "Rotational speed": selected_row["Rotational Speed (RPM)"],
        "Torque": selected_row["Torque (Nm)"],
        "Tool wear": selected_row["Tool Wear (min)"],
    }

    st.subheader("Sensor Gauges (Selected Reading)")
    row1 = st.columns(3, gap="medium")
    for col_widget, sensor_key in zip(row1, NUMERIC_FEATURE_COLUMNS[:3]):
        with col_widget:
            st.plotly_chart(
                build_sensor_gauge(sensor_key, float(readings[sensor_key])),
                width="stretch",
                config={"displayModeBar": False},
            )

    row2 = st.columns([1, 1, 1], gap="medium")
    for col_widget, sensor_key in zip(row2[:2], NUMERIC_FEATURE_COLUMNS[3:]):
        with col_widget:
            st.plotly_chart(
                build_sensor_gauge(sensor_key, float(readings[sensor_key])),
                width="stretch",
                config={"displayModeBar": False},
            )
    with row2[2]:
        temp_diff = float(readings["Process temperature"]) - float(readings["Air temperature"])
        mech_power_proxy = float(readings["Torque"]) * (float(readings["Rotational speed"]) * 2.0 * 3.14159265 / 60.0)
        render_html(
            f"""
            <div class="pm-card" style="height:220px; display:flex; flex-direction:column; justify-content:center;">
                <div style="font-size:0.8rem; font-weight:700; color:{COLOR_MUTED}; text-transform:uppercase; margin-bottom:0.6rem;">
                    Derived Operating Context
                </div>
                <div style="margin-bottom:0.7rem;">
                    <div style="font-size:0.82rem; color:{COLOR_MUTED};">Temperature Differential (Process − Air)</div>
                    <div style="font-size:1.35rem; font-weight:700; color:{COLOR_TEXT};">{temp_diff:.2f} K</div>
                </div>
                <div>
                    <div style="font-size:0.82rem; color:{COLOR_MUTED};">Shaft Power (Torque × ω)</div>
                    <div style="font-size:1.35rem; font-weight:700; color:{COLOR_PRIMARY};">{mech_power_proxy:,.0f} W</div>
                </div>
            </div>
            """
        )

    render_html("<div style='height: 0.5rem;'></div>")
    st.subheader("Baseline Comparison & Session Readings")

    ctrl_col1, ctrl_col2 = st.columns([1.1, 1.1], gap="medium")
    with ctrl_col1:
        st.caption("Standardized deviation (z-score) relative to the saved training scaler.")
    with ctrl_col2:
        metric_options = {
            "Air Temperature (K)": "Air Temperature (K)",
            "Process Temperature (K)": "Process Temperature (K)",
            "Rotational Speed (RPM)": "Rotational Speed (RPM)",
            "Torque (Nm)": "Torque (Nm)",
            "Tool Wear (min)": "Tool Wear (min)",
            "Failure Probability (%)": "Failure Probability (%)",
        }
        chosen_metric = st.selectbox(
            "Compare Sensor Across Session Checks",
            options=list(metric_options.keys()),
            index=3,
        )

    comp_col1, comp_col2 = st.columns([1.1, 1.1], gap="medium")

    with comp_col1:
        st.plotly_chart(
            build_zscore_comparison_chart(readings, bundle.scaler_stats),
            width="stretch",
            config={"displayModeBar": False},
        )

    with comp_col2:
        df = _history_to_dataframe(history).iloc[::-1].reset_index(drop=True)
        bar_colors = [COLOR_FAIL_TEXT if c == 1 else COLOR_PRIMARY for c in df["Predicted Class"]]
        check_labels = [f"#{i + 1}" for i in range(len(df))]

        comp_fig = go.Figure(
            go.Bar(
                x=check_labels,
                y=df[chosen_metric],
                marker_color=bar_colors,
                hovertemplate=(
                    "Check %{x}<br>"
                    f"{chosen_metric}: %{{y}}<br>"
                    "Status: %{customdata}<extra></extra>"
                ),
                customdata=df["Predicted Status"],
            )
        )
        comp_fig.update_layout(
            title=f"Recorded {chosen_metric} by Session Check",
            xaxis_title="Session Prediction Check",
            yaxis_title=chosen_metric,
            height=330,
            margin=dict(l=20, r=20, t=48, b=35),
            paper_bgcolor=COLOR_CARD,
            plot_bgcolor=COLOR_CARD,
            font={"family": "sans-serif", "color": COLOR_TEXT},
            yaxis=dict(gridcolor=COLOR_BORDER),
        )
        st.plotly_chart(comp_fig, width="stretch", config={"displayModeBar": False})


def render_about_project_page(bundle: ModelBundle) -> None:
    """Render documentation about the Predictive Maintenance system, model, and limitations."""
    render_page_header(
        "About Project",
        "Technical overview, monitored sensor schema, and interpretation guidelines.",
    )

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        render_html(
            f"""
            <div class="pm-card" style="min-height: 290px;">
                <h3 style="margin-top:0; color:{COLOR_TEXT};">System Overview</h3>
                <p style="color:{COLOR_MUTED}; line-height:1.6;">
                    This <strong>Predictive Maintenance</strong> web application evaluates industrial machine sensor
                    readings using your pre-trained <strong>XGBoost</strong> classification pipeline to flag potential
                    equipment failures before breakdowns occur.
                </p>
                <ul style="color:{COLOR_TEXT}; line-height:1.7; padding-left:1.2rem; margin-bottom:0;">
                    <li><strong>Preprocessing:</strong> Saved <code>ColumnTransformer</code> (<code>StandardScaler</code> for 5 numeric sensors + <code>OneHotEncoder</code> for <code>Type</code>)</li>
                    <li><strong>Classifier:</strong> Saved <code>XGBClassifier</code> (100 trees, binary logistic objective)</li>
                    <li><strong>Decision Threshold:</strong> <code>{bundle.threshold:.2f}</code> ({bundle.threshold * 100:.0f}% failure probability), loaded directly from <code>models/best_threshold.pkl</code></li>
                    <li><strong>Historical Test Accuracy:</strong> <code>{HISTORICAL_TEST_ACCURACY:.2f}%</code> (measured on historical test data, not live operational accuracy)</li>
                </ul>
            </div>
            """
        )

    with col2:
        render_html(
            f"""
            <div class="pm-card" style="min-height: 290px;">
                <h3 style="margin-top:0; color:{COLOR_TEXT};">Operational Guidelines & Limitations</h3>
                <ul style="color:{COLOR_TEXT}; line-height:1.7; padding-left:1.2rem; margin-bottom:0;">
                    <li><strong>Decision Support Only:</strong> Predictions estimate failure likelihood from six point-in-time readings and are not a guaranteed mechanical failure diagnosis.</li>
                    <li><strong>Probability Calibration:</strong> The saved <code>XGBClassifier</code> is not wrapped in an external probability calibrator, so raw confidence scores are omitted to avoid misleading certainty claims.</li>
                    <li><strong>Session-Only History:</strong> Prediction history is stored in active browser session state and cleared on page reload or restart. Export CSV to keep permanent records.</li>
                    <li><strong>Feature Integrity:</strong> All six inputs are validated and passed in exact pipeline order: <code>{", ".join(FEATURE_COLUMNS)}</code>.</li>
                </ul>
            </div>
            """
        )

    render_html("<div style='height: 0.9rem;'></div>")
    st.subheader("Monitored Input Features")
    schema_rows = [
        {
            "Feature Name": "Type",
            "Unit / Values": "L, M, H",
            "Description": "Machine product quality variant (Low, Medium, High).",
        },
        *[
            {
                "Feature Name": SENSOR_SPECS[col]["label"],
                "Unit / Values": SENSOR_SPECS[col]["unit"],
                "Description": SENSOR_SPECS[col]["description"],
            }
            for col in NUMERIC_FEATURE_COLUMNS
        ],
    ]
    st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)
