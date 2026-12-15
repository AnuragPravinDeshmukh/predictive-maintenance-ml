"""Automated verification tests for ML pipeline inference and Streamlit UI flows."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.prediction import (  # noqa: E402
    FEATURE_COLUMNS,
    MODEL_PATH,
    THRESHOLD_PATH,
    build_feature_dataframe,
    load_model_bundle,
    predict_machine_health,
    validate_sensor_inputs,
)


class TestPredictiveMaintenanceModel(unittest.TestCase):
    """Verify saved artifacts, preprocessing, validation, and predictions."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_model_bundle()

    def test_model_and_threshold_files_exist(self) -> None:
        self.assertTrue(MODEL_PATH.exists(), f"Missing model file: {MODEL_PATH}")
        self.assertTrue(THRESHOLD_PATH.exists(), f"Missing threshold file: {THRESHOLD_PATH}")

    def test_loaded_threshold_and_feature_schema(self) -> None:
        self.assertAlmostEqual(self.bundle.threshold, 0.45, places=6)
        self.assertEqual(list(self.bundle.feature_names), FEATURE_COLUMNS)
        self.assertFalse(self.bundle.is_calibrated)

    def test_feature_dataframe_order_and_dtypes(self) -> None:
        cleaned, _ = validate_sensor_inputs(
            {
                "Type": "m",
                "Air temperature": 298.1,
                "Process temperature": 308.6,
                "Rotational speed": 1551,
                "Torque": 42.8,
                "Tool wear": 0,
            }
        )
        df = build_feature_dataframe(cleaned)
        self.assertEqual(list(df.columns), FEATURE_COLUMNS)
        self.assertEqual(df.loc[0, "Type"], "M")
        for col in FEATURE_COLUMNS[1:]:
            self.assertEqual(df[col].dtype.name, "float64")

    def test_normal_prediction(self) -> None:
        result = predict_machine_health(
            {
                "Type": "M",
                "Air temperature": 298.1,
                "Process temperature": 308.6,
                "Rotational speed": 1551.0,
                "Torque": 42.8,
                "Tool wear": 0.0,
            },
            self.bundle,
        )
        self.assertEqual(result.predicted_class, 0)
        self.assertLess(result.failure_probability, self.bundle.threshold)
        self.assertEqual(result.status_label, "Machine Operating Normally")

    def test_failure_prediction(self) -> None:
        result = predict_machine_health(
            {
                "Type": "L",
                "Air temperature": 302.5,
                "Process temperature": 311.0,
                "Rotational speed": 1250.0,
                "Torque": 68.0,
                "Tool wear": 220.0,
            },
            self.bundle,
        )
        self.assertEqual(result.predicted_class, 1)
        self.assertGreaterEqual(result.failure_probability, self.bundle.threshold)
        self.assertEqual(result.status_label, "Potential Machine Failure Detected")

    def test_invalid_and_missing_inputs_rejected(self) -> None:
        valid = {
            "Type": "L",
            "Air temperature": 298.1,
            "Process temperature": 308.6,
            "Rotational speed": 1551.0,
            "Torque": 42.8,
            "Tool wear": 20.0,
        }

        missing = dict(valid)
        missing["Torque"] = None
        with self.assertRaises(ValueError):
            validate_sensor_inputs(missing)

        bad_type = dict(valid, Type="X")
        with self.assertRaises(ValueError):
            validate_sensor_inputs(bad_type)

        nan_val = dict(valid, **{"Air temperature": math.nan})
        with self.assertRaises(ValueError):
            validate_sensor_inputs(nan_val)

        neg_rpm = dict(valid, **{"Rotational speed": -10})
        with self.assertRaises(ValueError):
            validate_sensor_inputs(neg_rpm)

        zero_kelvin = dict(valid, **{"Air temperature": 0.0})
        with self.assertRaises(ValueError):
            validate_sensor_inputs(zero_kelvin)

        bool_val = dict(valid, Torque=True)
        with self.assertRaises(ValueError):
            validate_sensor_inputs(bool_val)


class TestStreamlitAppIntegration(unittest.TestCase):
    """End-to-end UI test using Streamlit's AppTest runner."""

    def test_full_navigation_prediction_history_and_clear(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"Initial run raised exception: {at.exception}")
        self.assertEqual(len(at.session_state["prediction_history"]), 0)

        # Navigate to Machine Prediction via sidebar radio
        at.sidebar.radio[0].set_value("Machine Prediction").run()
        self.assertFalse(at.exception)

        # Submit default (normal) sensor readings
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["prediction_history"]), 1)
        self.assertEqual(
            at.session_state["prediction_history"][0]["Predicted Status"],
            "Machine Operating Normally",
        )

        # Enter high-risk sensor readings and submit
        at.selectbox[0].set_value("L")
        at.number_input[0].set_value(302.5)  # Air temperature
        at.number_input[1].set_value(311.0)  # Process temperature
        at.number_input[2].set_value(1250.0)  # Rotational speed
        at.number_input[3].set_value(68.0)  # Torque
        at.number_input[4].set_value(220.0)  # Tool wear
        at.button[0].click().run()

        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["prediction_history"]), 2)
        self.assertEqual(
            at.session_state["prediction_history"][0]["Predicted Status"],
            "Potential Machine Failure Detected",
        )

        # Navigate to Sensor Analysis and verify charts render without errors
        at.sidebar.radio[0].set_value("Sensor Analysis").run()
        self.assertFalse(at.exception)

        # Navigate to About Project
        at.sidebar.radio[0].set_value("About Project").run()
        self.assertFalse(at.exception)

        # Navigate to Dashboard, verify search/filter, CSV download widget, and Clear History confirmation
        at.sidebar.radio[0].set_value("Dashboard").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe[0].value), 2)

        # Verify filtering by status works
        at.selectbox(key="dash_history_status").set_value("Potential Machine Failure Detected").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe[0].value), 1)
        at.selectbox(key="dash_history_status").set_value("All").run()

        # Verify invalid input (e.g., 0 K air temp) displays error without crashing
        at.sidebar.radio[0].set_value("Machine Prediction").run()
        at.number_input[0].set_value(0.0)
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertGreater(len(at.error), 0)

        # Back to Dashboard to test Clear History confirmation
        at.sidebar.radio[0].set_value("Dashboard").run()
        clear_btn = [b for b in at.button if b.label == "Clear History"][0]
        clear_btn.click().run()
        confirm_btn = [b for b in at.button if b.label == "Confirm Clear"][0]
        confirm_btn.click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["prediction_history"]), 0)


if __name__ == "__main__":
    unittest.main()
