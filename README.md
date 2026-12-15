# ⚙️ Predictive Maintenance System Using Machine Learning

An intelligent Machine Learning-based system that predicts potential industrial machine failures using operational and sensor data. The project uses an optimized **XGBoost Classifier** to identify potential failures and help industries reduce unexpected machine breakdowns, downtime, and maintenance costs.

---

## 📌 Table of Contents

- Project Overview
- Problem Statement
- Project Objectives
- Application Interface
- Features
- Technologies Used
- Machine Learning Workflow
- Model Performance
- Project Structure
- Installation and Execution
- How to Use the Application
- Future Improvements
- Author

---

## 1. Project Overview

Predictive Maintenance is an approach that uses historical machine data and Machine Learning to identify potential equipment failures before they happen.

This project analyzes machine operational parameters and predicts whether a machine is likely to experience a failure.

An XGBoost classification algorithm is used to train the prediction model. The trained model is intended to be integrated with an interactive Streamlit application, allowing users to provide machine readings and obtain predictions.

## 2. Problem Statement

Unexpected machine failures can cause:
- Production downtime.
- Increased maintenance costs.
- Equipment damage.
- Reduced operational efficiency.
- Production delays.

Traditional maintenance approaches often depend on fixed maintenance schedules or repairs after breakdowns.

This project explores a data-driven approach to predict potential failures in advance.

## 3. Project Objectives

- Analyze industrial machine sensor data.
- Perform data cleaning and preprocessing.
- Identify important features related to machine failures.
- Train an XGBoost classification model.
- Evaluate model performance using classification metrics.
- Optimize the prediction threshold.
- Develop an interactive application for machine failure prediction.

---

## 4. Application Interface

The application interface is designed to make machine failure prediction simple and understandable.

### Application Dashboard

<img width="1908" height="952" alt="Screenshot 2026-12-15 184624" src="https://github.com/user-attachments/assets/53ffb884-1caa-41e3-8720-76eeec8d9089" />

### Machine Input Interface

<img width="1911" height="1022" alt="Screenshot 2026-12-15 184656" src="https://github.com/user-attachments/assets/b77f9780-304f-44cb-9ad3-52273c8e17f1" />

### Prediction Results

<img width="1900" height="868" alt="Screenshot 2026-12-15 184925" src="https://github.com/user-attachments/assets/97481cbb-8618-412e-98fa-a735ea21e0a0" />

### Sensor Analysis

<img width="1917" height="1035" alt="Screenshot 2026-12-15 184707" src="https://github.com/user-attachments/assets/ed625a5d-04ed-4bd4-ab1c-a870c45862ef" />

### About Project

<img width="1908" height="993" alt="Screenshot 2026-12-15 184717" src="https://github.com/user-attachments/assets/5b8bdde3-3d6c-4ddc-9aac-bf5f62ef7a08" />

---

## 5. Key Features

- **Machine Failure Prediction:** Predicts potential machine failures using trained ML models.
- **XGBoost Classification:** Uses XGBoost for classification.
- **Threshold Optimization:** Uses an optimized classification threshold.
- **Interactive Interface:** Provides a user-friendly application interface.
- **Model Evaluation:** Evaluates performance using multiple classification metrics.
- **Data-Driven Approach:** Uses machine operational data for prediction.

---

## 6. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis |
| Scikit-learn | Preprocessing and evaluation |
| XGBoost | Machine Learning algorithm |
| Streamlit | Web application |
| Joblib | Model serialization |

---

## 7. Machine Learning Workflow

The project follows these steps:

1. Dataset Collection
2. Exploratory Data Analysis (EDA)
3. Data Cleaning
4. Data Preprocessing
5. Feature Selection
6. Train-Test Split
7. XGBoost Model Training
8. Model Evaluation
9. Threshold Optimization
10. Model Saving
11. Application Integration

---

## 8. Model Performance

The final XGBoost model achieved the following evaluation results:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 98.75% |
| Precision | 90.57% |
| Recall | 70.59% |
| F1-Score | 79.34% |

### Understanding the Results

- **Accuracy:** Percentage of correct predictions.
- **Precision:** How many predicted failures were actually failures.
- **Recall:** How many actual failures were correctly identified.
- **F1-Score:** Balance between precision and recall.

The recall score is particularly important in predictive maintenance because missing an actual machine failure can be costly.

---

## 9. Project Structure

```text
predictive-maintenance-ml/
│
├── data/
│   └── dataset.csv
│
├── notebooks/
│   └── predictive_maintenance.ipynb
│
├── models/
│   ├── predictive_maintenance_xgboost.pkl
│   └── best_threshold.pkl
│
├── screenshots/
│   ├── dashboard.png
│   ├── input-interface.png
│   └── prediction-result.png
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

*The above structure is illustrative. Update it according to your actual project folders and filenames.*

---

## 10. How to Use the Application

1. Open the Predictive Maintenance application.
2. Navigate to the machine prediction section.
3. Enter the required machine operational and sensor parameters.
4. Click the prediction button.
5. View the predicted machine condition.
6. Review the prediction result.

---

## 11. Future Improvements

- Real-time IoT sensor integration.
- Machine failure type prediction.
- Maintenance recommendation system.
- Real-time machine health monitoring.
- Cloud deployment.
- Advanced model monitoring and performance tracking.

---

## 12. Author

**Anurag Deshmukh**

B.Tech – Artificial Intelligence

GitHub: [AnuragPravinDeshmukh](https://github.com/AnuragPravinDeshmukh)

---

## ⭐ If You Find This Project Useful

Feel free to explore the repository and share your feedback.

**Built with Python, Machine Learning and XGBoost.**
