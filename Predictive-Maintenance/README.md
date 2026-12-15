# Predictive Maintenance Web Application

An industrial machine-monitoring and failure prediction dashboard built with **Streamlit**, **Scikit-learn**, **XGBoost**, and **Plotly** using a pre-trained classification pipeline.

## Project Structure

```text
Predictive-Maintenance/
├── .streamlit/
│   └── config.toml                          # Light industrial Streamlit theme
├── models/
│   ├── predictive_maintenance_xgboost.pkl   # Saved preprocessing + XGBoost pipeline
│   └── best_threshold.pkl                   # Saved decision threshold (0.45)
├── app/
│   ├── __init__.py
│   ├── app.py                               # Main Streamlit entry point & sidebar navigation
│   ├── prediction.py                        # Model loading, input validation & ML inference
│   ├── dashboard.py                         # Dashboard, Machine Prediction, Sensor Analysis & About pages
│   └── components.py                        # Light-theme CSS, KPI cards, Plotly charts & history table
├── tests/
│   └── test_prediction.py                   # Unit & Streamlit UI integration tests
├── requirements.txt
├── .gitignore
└── README.md
```

## Features

- **Dashboard**: Session KPI cards (`Total Predictions`, `Normal Predictions`, `Failure Alerts`, and `Model Accuracy` clearly labeled as `98.75%` historical test accuracy), empty-state handling without fabricated telemetry, and interactive session activity charts.
- **Machine Prediction**: Logical 3-section sensor input form (`Machine Information`, `Temperature Readings`, `Mechanical Readings`) with validation, probability progress bar & Plotly gauge, threshold classification (`probability >= 0.45`), maintenance recommendations, and disclaimers.
- **Sensor Analysis**: Interactive Plotly gauges for all five numeric sensors with clear units (`K`, `RPM`, `Nm`, `minutes`), standardized deviation comparison against the fitted training `StandardScaler` baseline, and session check comparison charts.
- **Prediction History**: Session-scoped table with text search, status & machine-type filtering, confirmation-guarded `Clear History`, and `Download CSV`.

## Setup & Installation

1. Create and activate the virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

> **Note:** `scikit-learn==1.6.1` and `imbalanced-learn==0.13.0` are pinned to match the serialized preprocessing pipeline in `models/predictive_maintenance_xgboost.pkl`.

## Running the Application

From the project root directory:

```powershell
.\.venv\Scripts\streamlit.exe run app\app.py
```

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Sample Test Inputs

- **Normal Operating Example**:
  - `Type`: `M` | `Air Temperature`: `298.1 K` | `Process Temperature`: `308.6 K` | `Rotational Speed`: `1551 RPM` | `Torque`: `42.8 Nm` | `Tool Wear`: `0 min`
- **Potential Failure Example**:
  - `Type`: `L` | `Air Temperature`: `302.5 K` | `Process Temperature`: `311.0 K` | `Rotational Speed`: `1250 RPM` | `Torque`: `68.0 Nm` | `Tool Wear`: `220 min`
