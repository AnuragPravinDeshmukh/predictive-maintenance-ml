"""Machine learning inference and validation logic for Predictive Maintenance.

This module is intentionally decoupled from the Streamlit UI so model loading,
input validation, and inference can be tested and reused independently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import math
from pathlib import Path
import struct
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from xgboost.core import XGBoostError

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "predictive_maintenance_xgboost.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "best_threshold.pkl"

FEATURE_COLUMNS: list[str] = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]

NUMERIC_FEATURE_COLUMNS: list[str] = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]

VALID_MACHINE_TYPES: tuple[str, ...] = ("L", "M", "H")
MACHINE_TYPE_LABELS: dict[str, str] = {
    "L": "L — Low Quality Variant",
    "M": "M — Medium Quality Variant",
    "H": "H — High Quality Variant",
}

HISTORICAL_TEST_ACCURACY: float = 98.75

SENSOR_SPECS: dict[str, dict[str, Any]] = {
    "Air temperature": {
        "label": "Air Temperature",
        "unit": "K",
        "default": 298.1,
        "min_val": 200.0,
        "max_val": 450.0,
        "step": 0.1,
        "typical_min": 295.0,
        "typical_max": 305.0,
        "description": "Ambient air temperature around the machine in Kelvin (typical ~295–305 K).",
    },
    "Process temperature": {
        "label": "Process Temperature",
        "unit": "K",
        "default": 308.6,
        "min_val": 200.0,
        "max_val": 500.0,
        "step": 0.1,
        "typical_min": 305.0,
        "typical_max": 315.0,
        "description": "Internal manufacturing process temperature in Kelvin (typical ~305–315 K).",
    },
    "Rotational speed": {
        "label": "Rotational Speed",
        "unit": "RPM",
        "default": 1551.0,
        "min_val": 0.0,
        "max_val": 10000.0,
        "step": 10.0,
        "typical_min": 1150.0,
        "typical_max": 2900.0,
        "description": "Spindle rotational speed in revolutions per minute (typical ~1,150–2,900 RPM).",
    },
    "Torque": {
        "label": "Torque",
        "unit": "Nm",
        "default": 42.8,
        "min_val": 0.0,
        "max_val": 500.0,
        "step": 0.5,
        "typical_min": 3.0,
        "typical_max": 77.0,
        "description": "Rotational force applied on the shaft in Newton-meters (typical ~3–77 Nm).",
    },
    "Tool wear": {
        "label": "Tool Wear",
        "unit": "minutes",
        "default": 20.0,
        "min_val": 0.0,
        "max_val": 1000.0,
        "step": 1.0,
        "typical_min": 0.0,
        "typical_max": 255.0,
        "description": "Cumulative cutting tool usage time in minutes (typical 0–255 min).",
    },
}


@dataclass(frozen=True)
class ModelBundle:
    """Loaded preprocessing + classification pipeline and metadata."""

    pipeline: Any
    threshold: float
    is_calibrated: bool
    feature_names: tuple[str, ...]
    scaler_stats: dict[str, tuple[float, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class PredictionResult:
    """Structured output returned from a single machine health prediction."""

    timestamp: str
    inputs: dict[str, Any]
    failure_probability: float
    predicted_class: int
    threshold: float
    status_label: str
    recommendation: str
    warnings: list[str] = field(default_factory=list)
    is_calibrated: bool = False


def _parse_ubjson(buf: bytes, pos: int = 0) -> tuple[Any, int]:
    """Decode a UBJSON payload into Python primitives (used only for fallback loading)."""
    marker = chr(buf[pos])
    pos += 1
    if marker == "Z":
        return None, pos
    if marker == "T":
        return True, pos
    if marker == "F":
        return False, pos
    if marker == "i":
        return struct.unpack(">b", buf[pos : pos + 1])[0], pos + 1
    if marker == "U":
        return buf[pos], pos + 1
    if marker == "I":
        return struct.unpack(">h", buf[pos : pos + 2])[0], pos + 2
    if marker == "l":
        return struct.unpack(">i", buf[pos : pos + 4])[0], pos + 4
    if marker == "L":
        return struct.unpack(">q", buf[pos : pos + 8])[0], pos + 8
    if marker == "d":
        return struct.unpack(">f", buf[pos : pos + 4])[0], pos + 4
    if marker == "D":
        return struct.unpack(">d", buf[pos : pos + 8])[0], pos + 8
    if marker == "S":
        length, pos = _parse_ubjson(buf, pos)
        return buf[pos : pos + length].decode("utf-8", "replace"), pos + length
    if marker == "[":
        if chr(buf[pos]) == "$":
            elem_type = chr(buf[pos + 1])
            pos += 2
            if chr(buf[pos]) != "#":
                raise ValueError("Invalid typed UBJSON array without count marker.")
            pos += 1
            count, pos = _parse_ubjson(buf, pos)
            fmt_map = {
                "i": (">b", 1),
                "U": ("B", 1),
                "I": (">h", 2),
                "l": (">i", 4),
                "L": (">q", 8),
                "d": (">f", 4),
                "D": (">d", 8),
            }
            if elem_type not in fmt_map:
                raise ValueError(f"Unsupported UBJSON typed array element: {elem_type!r}")
            fmt, width = fmt_map[elem_type]
            items = [
                struct.unpack(fmt, buf[pos + i * width : pos + (i + 1) * width])[0]
                for i in range(count)
            ]
            return items, pos + count * width
        if chr(buf[pos]) == "#":
            pos += 1
            count, pos = _parse_ubjson(buf, pos)
            items = []
            for _ in range(count):
                val, pos = _parse_ubjson(buf, pos)
                items.append(val)
            return items, pos
        items = []
        while chr(buf[pos]) != "]":
            val, pos = _parse_ubjson(buf, pos)
            items.append(val)
        return items, pos + 1
    if marker == "{":
        mapping: dict[str, Any] = {}
        while chr(buf[pos]) != "}":
            key_len, pos = _parse_ubjson(buf, pos)
            key = buf[pos : pos + key_len].decode("utf-8", "replace")
            pos += key_len
            val, pos = _parse_ubjson(buf, pos)
            mapping[key] = val
        return mapping, pos + 1
    raise ValueError(f"Unsupported UBJSON marker {marker!r} at offset {pos - 1}.")


def _load_pipeline_with_booster_fallback(model_path: Path) -> Any:
    """Load the saved pipeline, recovering the XGBoost Booster JSON if UBJSON unserialization rejects Config."""
    try:
        return joblib.load(model_path)
    except XGBoostError:
        captured_buffers: list[bytearray] = []
        original_setstate = xgb.core.Booster.__setstate__

        def _capture_setstate(self: xgb.core.Booster, state: dict[str, Any]) -> None:
            raw_handle = state.get("handle")
            if raw_handle is not None:
                captured_buffers.append(bytearray(raw_handle))
            state_copy = dict(state)
            state_copy["handle"] = None
            self.__dict__.update(state_copy)

        xgb.core.Booster.__setstate__ = _capture_setstate  # type: ignore[method-assign]
        try:
            pipeline = joblib.load(model_path)
        finally:
            xgb.core.Booster.__setstate__ = original_setstate  # type: ignore[method-assign]

        if not captured_buffers:
            raise RuntimeError("Failed to extract XGBoost Booster state from saved pipeline.")

        ubj_payload, _ = _parse_ubjson(bytes(captured_buffers[0]))
        if "Model" not in ubj_payload:
            raise RuntimeError("Saved XGBoost buffer is missing the expected 'Model' section.")

        booster = xgb.Booster()
        booster.load_model(bytearray(json.dumps(ubj_payload["Model"]).encode("utf-8")))

        model_step = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else None
        if model_step is None:
            raise RuntimeError("Saved pipeline does not contain a 'model' step.")
        model_step._Booster = booster
        return pipeline


def _is_model_calibrated(pipeline: Any) -> bool:
    """Check whether the final classifier uses explicit probability calibration."""
    estimator = pipeline.named_steps.get("model", pipeline) if hasattr(pipeline, "named_steps") else pipeline
    class_name = type(estimator).__name__
    return "Calibrated" in class_name or hasattr(estimator, "calibrated_classifiers_")


def _extract_scaler_stats(pipeline: Any) -> dict[str, tuple[float, float]]:
    """Read fitted StandardScaler mean and std per numeric feature from the saved pipeline."""
    stats: dict[str, tuple[float, float]] = {}
    preproc = pipeline.named_steps.get("preprocessing") if hasattr(pipeline, "named_steps") else None
    if preproc is None or not hasattr(preproc, "named_transformers_"):
        return stats
    num_transformer = preproc.named_transformers_.get("num")
    if num_transformer is None or not hasattr(num_transformer, "mean_") or not hasattr(num_transformer, "scale_"):
        return stats
    feature_names = getattr(num_transformer, "feature_names_in_", NUMERIC_FEATURE_COLUMNS)
    for col, mean_val, scale_val in zip(feature_names, num_transformer.mean_, num_transformer.scale_):
        stats[str(col)] = (float(mean_val), float(scale_val))
    return stats


def load_model_bundle(
    model_path: Path = MODEL_PATH,
    threshold_path: Path = THRESHOLD_PATH,
) -> ModelBundle:
    """Load and validate the saved ML pipeline and classification threshold."""
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model file not found: {model_path}")
    if not threshold_path.exists():
        raise FileNotFoundError(f"Saved threshold file not found: {threshold_path}")

    pipeline = _load_pipeline_with_booster_fallback(model_path)
    threshold = float(joblib.load(threshold_path))
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"Loaded threshold {threshold} is outside the valid (0, 1) range.")

    feature_names = tuple(str(col) for col in getattr(pipeline, "feature_names_in_", FEATURE_COLUMNS))
    if list(feature_names) != FEATURE_COLUMNS:
        raise ValueError(
            f"Pipeline feature schema mismatch. Expected {FEATURE_COLUMNS}, got {list(feature_names)}."
        )

    return ModelBundle(
        pipeline=pipeline,
        threshold=threshold,
        is_calibrated=_is_model_calibrated(pipeline),
        feature_names=feature_names,
        scaler_stats=_extract_scaler_stats(pipeline),
    )


def validate_sensor_inputs(raw_inputs: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Validate and coerce all six machine sensor inputs.

    Returns ``(cleaned_inputs, advisory_warnings)`` or raises ``ValueError`` on
    missing, non-numeric, NaN/Inf, or physically invalid readings.
    """
    if not isinstance(raw_inputs, dict):
        raise ValueError("Sensor inputs must be provided as a dictionary.")

    missing = [col for col in FEATURE_COLUMNS if col not in raw_inputs or raw_inputs[col] is None]
    if missing:
        raise ValueError(f"Missing required sensor reading(s): {', '.join(missing)}.")

    machine_type = str(raw_inputs["Type"]).strip().upper()
    if machine_type not in VALID_MACHINE_TYPES:
        raise ValueError(
            f"Invalid Machine Type '{raw_inputs['Type']}'. Allowed values: {', '.join(VALID_MACHINE_TYPES)}."
        )

    cleaned: dict[str, Any] = {"Type": machine_type}
    warnings: list[str] = []

    for col in NUMERIC_FEATURE_COLUMNS:
        raw_val = raw_inputs[col]
        if isinstance(raw_val, bool):
            raise ValueError(f"'{col}' must be a numeric value, not a boolean.")
        if isinstance(raw_val, str) and not raw_val.strip():
            raise ValueError(f"'{col}' cannot be empty.")
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"'{col}' must be a valid number (got {raw_val!r}).") from exc

        if not math.isfinite(num_val):
            raise ValueError(f"'{col}' must be a finite numeric value.")

        spec = SENSOR_SPECS[col]
        if num_val < spec["min_val"] or num_val > spec["max_val"]:
            raise ValueError(
                f"{spec['label']} ({num_val} {spec['unit']}) is outside the valid range "
                f"[{spec['min_val']}, {spec['max_val']} {spec['unit']}]."
            )

        if num_val < spec["typical_min"] or num_val > spec["typical_max"]:
            warnings.append(
                f"{spec['label']} ({num_val:.2f} {spec['unit']}) is outside the typical operating range "
                f"({spec['typical_min']}–{spec['typical_max']} {spec['unit']})."
            )

        cleaned[col] = num_val

    if cleaned["Process temperature"] < cleaned["Air temperature"]:
        warnings.append(
            "Process temperature is lower than air temperature, which is unusual in normal operation."
        )

    return cleaned, warnings


def build_feature_dataframe(cleaned_inputs: dict[str, Any]) -> pd.DataFrame:
    """Build a single-row DataFrame preserving exact feature names, order, and dtypes."""
    row = {
        "Type": str(cleaned_inputs["Type"]),
        "Air temperature": float(cleaned_inputs["Air temperature"]),
        "Process temperature": float(cleaned_inputs["Process temperature"]),
        "Rotational speed": float(cleaned_inputs["Rotational speed"]),
        "Torque": float(cleaned_inputs["Torque"]),
        "Tool wear": float(cleaned_inputs["Tool wear"]),
    }
    df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    df["Type"] = df["Type"].astype(object)
    for col in NUMERIC_FEATURE_COLUMNS:
        df[col] = df[col].astype(np.float64)
    return df


def predict_machine_health(
    raw_inputs: dict[str, Any],
    bundle: ModelBundle,
    timestamp: str | None = None,
) -> PredictionResult:
    """Validate inputs, run preprocessing + XGBoost pipeline, and classify using the saved threshold."""
    cleaned_inputs, warnings = validate_sensor_inputs(raw_inputs)
    input_df = build_feature_dataframe(cleaned_inputs)

    proba_matrix = bundle.pipeline.predict_proba(input_df)
    failure_probability = float(np.clip(proba_matrix[:, 1][0], 0.0, 1.0))
    predicted_class = int(failure_probability >= bundle.threshold)

    if predicted_class == 0:
        status_label = "Machine Operating Normally"
        recommendation = (
            "No failure detected by the model. Continue regular monitoring and scheduled maintenance."
        )
    else:
        status_label = "Potential Machine Failure Detected"
        recommendation = (
            "Potential failure detected. Inspect the machine and schedule maintenance as appropriate."
        )

    ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return PredictionResult(
        timestamp=ts,
        inputs=cleaned_inputs,
        failure_probability=failure_probability,
        predicted_class=predicted_class,
        threshold=bundle.threshold,
        status_label=status_label,
        recommendation=recommendation,
        warnings=warnings,
        is_calibrated=bundle.is_calibrated,
    )
