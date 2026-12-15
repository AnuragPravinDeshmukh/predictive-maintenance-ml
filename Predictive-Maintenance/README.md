# ⚙️ Predictive Maintenance System

<p align="center">

  **An Intelligent Industrial Machine Failure Prediction System**

  Built using Python, Streamlit, Scikit-learn, XGBoost and Plotly.

  ![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
  ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
  ![XGBoost](https://img.shields.io/badge/XGBoost-189F75?style=for-the-badge)
  ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
  ![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

</p>

---

## 📌 Overview

Predictive Maintenance is a Machine Learning-based web application designed to predict potential industrial machine failures using machine operational and sensor data.

The application uses a pre-trained **XGBoost classification pipeline** to analyze machine parameters and estimate the probability of failure.

It provides an interactive dashboard where users can enter machine readings, view prediction results, analyze sensor conditions, and maintain prediction history.

The primary goal is to help industries identify potential machine failures earlier, reduce unexpected downtime, and support better maintenance planning.

---

## 🖥️ Application Preview

### Dashboard

The dashboard provides an overview of prediction activities through KPI cards and interactive visualizations.

![Dashboard](screenshots/dashboard.png)

### Machine Failure Prediction

Users can enter machine information and sensor readings to generate failure predictions.

![Machine Prediction](screenshots/prediction.png)

### Sensor Analysis

Interactive Plotly gauges and sensor deviation comparisons help users understand machine operating conditions.

![Sensor Analysis](screenshots/sensor-analysis.png)

### Prediction History

View previous prediction results, filter records, search history, and download prediction data as CSV.

![Prediction History](screenshots/history.png)

> **Note:** Add your actual application screenshots to the `screenshots/` folder using the filenames shown above.

---

## ✨ Key Features

### 1. Interactive Dashboard
- Total Predictions
- Normal Predictions
- Failure Alerts
- Historical Model Accuracy
- Interactive session activity charts
- Empty-state handling when no predictions exist

### 2. Machine Failure Prediction
- Three-section sensor input form.
- Machine Information.
- Temperature Readings.
- Mechanical Readings.
- Input validation.
- Failure probability calculation.
- Interactive Plotly probability gauge.
- Classification based on an optimized threshold of 0.45.
- Maintenance recommendations.

### 3. Sensor Analysis
- Interactive gauges for five numeric sensor parameters.
- Sensor readings with appropriate measurement units.
- Standardized deviation comparison against the training StandardScaler baseline.
- Session-based sensor comparison charts.

### 4. Prediction History
- Session-based prediction history.
- Search functionality.
- Machine type filtering.
- Prediction status filtering.
- CSV export.
- Confirmation before clearing history.

---

## 🧠 Machine Learning Model

The project uses an **XGBoost Classifier** for machine failure prediction.

The trained model is saved as a serialized preprocessing and classification pipeline.

### Model Workflow

```mermaid
flowchart TD
    A["Machine Sensor Dataset"] --> B["Exploratory Data Analysis"]
    B --> C["Data Cleaning & Preprocessing"]
    C --> D["Feature Preparation"]
    D --> E["Train-Test Split"]
    E --> F["XGBoost Model Training"]
    F --> G["Model Evaluation"]
    G --> H["Threshold Optimization"]
    H --> I["Save Trained Pipeline"]
    I --> J["Streamlit Application"]
    J --> K["Machine Failure Prediction"]
```

### Model Performance

The final evaluated XGBoost model achieved the following results:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 98.75% |
| Precision | 90.57% |
| Recall | 70.59% |
| F1-Score | 79.34% |

**Important:** These are historical test-set evaluation results, not guaranteed real-world prediction accuracy.

### Decision Threshold

The application uses an optimized classification threshold of **0.45**.

- Probability below 0.45: Normal Prediction
- Probability equal to or above 0.45: Failure Alert

This threshold is used to convert the model's predicted failure probability into a classification result.

---

## 🛠️ Technologies Used

| Technology | Application |
|---|---|
| Python | Core programming |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing and model evaluation |
| XGBoost | Failure classification |
| Plotly | Interactive visualizations |
| Streamlit | Web application |
| Joblib / Pickle | Model serialization |
| Unittest | Application testing |

---

## 📂 Project Structure

```text
Predictive-Maintenance/
│
├── .streamlit/
│   └── config.toml
│
├── models/
│   ├── predictive_maintenance_xgboost.pkl
│   └── best_threshold.pkl
│
├── app/
│   ├── __init__.py
│   ├── app.py
│   ├── prediction.py
│   ├── dashboard.py
│   └── components.py
│
├── tests/
│   └── test_prediction.py
│
├── screenshots/
│   ├── dashboard.png
│   ├── prediction.png
│   ├── sensor-analysis.png
│   └── history.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

### Main Files Explained

| File | Description |
|---|---|
| `app/app.py` | Main Streamlit entry point and navigation |
| `app/prediction.py` | Model loading, input validation and ML inference |
| `app/dashboard.py` | Dashboard, prediction, sensor analysis and about pages |
| `app/components.py` | UI components, CSS, KPI cards and Plotly charts |
| `models/predictive_maintenance_xgboost.pkl` | Saved preprocessing and XGBoost pipeline |
| `models/best_threshold.pkl` | Saved decision threshold |
| `tests/test_prediction.py` | Unit and Streamlit UI integration tests |
| `requirements.txt` | Required Python libraries |

---

## 🧪 Running Tests

The project includes unit tests and Streamlit UI integration tests.

To execute the test suite, run:

```powershell
python -m unittest discover -s tests -v
```

The command discovers and executes the test cases inside the `tests` directory.

---

## 🔍 Sample Test Inputs

You can use the following sample inputs to test the application.

### Normal Operating Example

| Parameter | Value |
|---|---:|
| Machine Type | M |
| Air Temperature | 298.1 K |
| Process Temperature | 308.6 K |
| Rotational Speed | 1551 RPM |
| Torque | 42.8 Nm |
| Tool Wear | 0 min |

### Potential Failure Example

| Parameter | Value |
|---|---:|
| Machine Type | L |
| Air Temperature | 302.5 K |
| Process Temperature | 311.0 K |
| Rotational Speed | 1250 RPM |
| Torque | 68.0 Nm |
| Tool Wear | 220 min |

*These are sample test inputs. Actual predictions depend on the trained model and its preprocessing pipeline.*

---

## 🔮 Future Improvements

- Real-time industrial sensor integration.
- IoT-based machine monitoring.
- Machine failure type classification.
- Maintenance scheduling recommendations.
- Cloud deployment.
- Advanced prediction analytics.
- Historical machine health monitoring.

---

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes.

The predictions are based on a trained Machine Learning model and should not be treated as a replacement for professional industrial inspection or maintenance procedures.

---

## 👨‍💻 Author

**Anurag Deshmukh**

B.Tech – Artificial Intelligence

GitHub: [AnuragPravinDeshmukh](https://github.com/AnuragPravinDeshmukh)

---

<p align="center">

  **Built with Python, Machine Learning and Streamlit.**

  ⭐ If you find this project interesting, consider giving the repository a star!

</p>
