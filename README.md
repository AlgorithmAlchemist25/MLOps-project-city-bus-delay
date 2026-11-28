
# MLOps Project – City Bus Delay Prediction

## SCSE3040 – Machine Learning Operations (MLOps) Mini Project

### Project Information

| Field | Details |
|---|---|
| Group ID | G166 |
| Problem ID | MP156 |
| Problem Title | City Bus Delay Prediction (Jaipur) |
| Course | SCSE3040 – MLOps |
| Batch | 82 |
| Faculty | Dr. Ravi Pratap |

---

## 1. Project Overview

City Bus Delay Prediction is a machine learning project focused on predicting bus delays in Jaipur using historical transportation data. The goal is to develop a machine learning model that estimates the delay in minutes based on relevant trip information.

This project follows an **MLOps approach**, covering the complete machine learning lifecycle, including data versioning, data quality analysis, preprocessing, model training, experiment tracking, testing, deployment, monitoring, and retraining.

Instead of building only a predictive model, the project aims to create a reproducible and maintainable machine learning pipeline that can handle changes in data and support reliable predictions.

---

## 2. Problem Statement

Bus delays can be affected by multiple factors, including route distance, number of stops, passenger count, weather conditions, temperature, departure time, and other operational factors.

The objective of this project is to build a machine learning regression model that predicts bus delay in minutes using historical bus trip data.

The project also focuses on identifying data quality issues, monitoring changes in incoming data, evaluating model performance, and retraining the model when necessary.

---

## 3. Project Objectives

The major objectives of this project are:

- Analyze the provided bus delay datasets and identify data quality issues.
- Implement a reproducible data cleaning and preprocessing pipeline.
- Track datasets and their versions using Data Version Control (DVC).
- Train and evaluate multiple machine learning regression models.
- Track experiments, parameters, metrics, and models using MLflow.
- Register models and maintain a champion model.
- Develop a prediction API using FastAPI.
- Implement automated testing using pytest.
- Containerize the application using Docker.
- Automate testing using GitHub Actions.
- Prepare Kubernetes deployment and service configurations.
- Monitor data drift and evaluate model performance on new data.
- Retrain and compare models to determine whether a new model should be promoted.
- Generate predictions for the final holdout dataset.

---

## 4. Machine Learning Task

| Property | Description |
|---|---|
| Problem Type | Supervised Learning |
| ML Task | Regression |
| Target Variable | `delay_min` |
| Target Description | Bus delay in minutes |
| Evaluation Metric | Mean Absolute Error (MAE) |
| Framework | Scikit-learn |

The model will learn patterns from historical bus trip data and use them to predict delay values for unseen records.

Mean Absolute Error (MAE) will be used to measure the average absolute difference between actual and predicted delay values. Lower MAE indicates better prediction performance.

---

## 5. Dataset Description

The project uses the datasets provided for problem MP156.

| Dataset | Purpose |
|---|---|
| `train.csv` | Historical labeled data used for data investigation, preprocessing, model training, and evaluation. |
| `later.csv` | Later-period data used for model evaluation, drift analysis, and retraining experiments. |
| `holdout_features.csv` | Unseen data used to generate final predictions. |

The holdout dataset will be kept separate from model training and used for final prediction generation.

---

## 6. MLOps Workflow

The project follows a structured machine learning lifecycle.

### Stage 1 – Repository Setup and Data Versioning

- Set up the GitHub repository and project structure.
- Initialize Git for version control.
- Initialize DVC for dataset versioning.
- Analyze the original training dataset.
- Identify data quality issues and document findings.

### Stage 2 – Data Cleaning, Model Training and Experiment Tracking

- Develop reusable data cleaning and preprocessing functions.
- Handle identified data inconsistencies and invalid values.
- Train multiple machine learning regression models.
- Evaluate models using Mean Absolute Error (MAE).
- Track experiments using MLflow.
- Register trained models and maintain model versions.
- Implement automated tests using pytest.

### Stage 3 – Model Deployment and Infrastructure

- Develop a prediction service using FastAPI.
- Implement prediction and health-check endpoints.
- Validate incoming prediction requests.
- Containerize the application using Docker.
- Implement automated testing using GitHub Actions.
- Prepare Kubernetes deployment and service configurations.
- Implement structured logging for prediction requests.

### Stage 4 – Monitoring, Drift Detection and Retraining

- Analyze changes between training and later-period datasets.
- Calculate data drift using Population Stability Index (PSI).
- Evaluate model performance across different depot zones.
- Train a new model using additional data.
- Compare the original and retrained models.
- Apply the specified model promotion criteria.
- Generate predictions for the final holdout dataset.
- Document findings and final evaluation results.

---

## 7. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data analysis and preprocessing |
| NumPy | Numerical computations |
| Scikit-learn | Model training and evaluation |
| MLflow | Experiment tracking and model registry |
| DVC | Dataset versioning |
| FastAPI | Prediction API development |
| Pydantic | Input validation |
| Pytest | Automated testing |
| Docker | Application containerization |
| Git & GitHub | Version control and collaboration |
| GitHub Actions | Continuous integration and automated testing |
| Kubernetes | Container deployment and management |
| Python Logging | Application logging and monitoring |

---

## 8. Project Structure

The repository will be organized into modular components to separate data processing, model training, deployment, testing, and monitoring.

```text
MLOps-project-city-bus-delay/
│
├── README.md
├── requirements.txt
├── params.yaml
├── Dockerfile
├── .dockerignore
│
├── data/
│   └── raw/
│
├── src/
│   └── mp156/
│       ├── __init__.py
│       ├── data.py
│       ├── clean.py
│       ├── train.py
│       ├── evaluate.py
│       ├── monitor.py
│       └── predict.py
│
├── app/
│   └── main.py
│
├── tests/
│   ├── test_clean.py
│   ├── test_model.py
│   └── test_api.py
│
├── models/
│
├── reports/
│   └── findings.yaml
│
├── predictions/
│
├── k8s/
│   ├── deployment.yaml
│   └── service.yaml
│
└── .github/
    └── workflows/
        └── ci.yml
```

---

## 9. Model Monitoring and Retraining

Model monitoring is an important part of the MLOps lifecycle. Changes in incoming data can affect the performance and reliability of a trained model.

This project will use Population Stability Index (PSI) to compare numerical feature distributions between the training dataset and later-period data.

The retraining process will involve:

- Evaluating the original model on later-period data.
- Analyzing performance across depot zones.
- Training a new model using additional data.
- Comparing the original and retrained models using MAE.
- Promoting the new model only if it satisfies the specified improvement criteria.

The selected champion model will be used to generate final holdout predictions.

---

## 10. Team Members

| Enrollment Number | Name |
|---|---|
| S24CSEU2110 | Isha katiyar |
| S24CSEU2126 | Janavi Arora |

---

## 11. Expected Outcomes

By the end of the project, we aim to deliver:

- A reproducible data processing and machine learning pipeline.
- Data quality analysis and documented findings.
- Tracked machine learning experiments.
- A registered and versioned machine learning model.
- A tested prediction API.
- A Dockerized application.
- An automated CI workflow.
- Kubernetes deployment configuration.
- Data drift analysis and retraining workflow.
- Final predictions for the holdout dataset.

---

## 12. Project Status

**Status:** In Progress

This repository is being developed as part of the SCSE3040 MLOps mini project. Each stage will be implemented, tested, and documented as the project progresses.

---

## 13. Acknowledgement

This project is developed as part of the SCSE3040 – Machine Learning Operations (MLOps) mini project assignment.

**Problem:** MP156 – City Bus Delay Prediction (Jaipur)  
**Group:** G166  
**Batch:** 82
