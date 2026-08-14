# Heart Disease Predictor

A machine learning web application built with Streamlit and scikit-learn to predict the likelihood of heart disease based on clinical patient indicators.

---

## Overview

The Heart Disease Predictor provides an interactive interface for evaluating cardiovascular disease risk using patient health metrics. The project utilizes models trained on the Cleveland Heart Disease dataset, supporting both Logistic Regression and Random Forest classification with real-time probability estimates.

---

## Features

- **Interactive Web Interface**: User-friendly form built with Streamlit to input medical indicators.
- **Model Selection**: Switch between Logistic Regression and Random Forest Classifier models.
- **Real-Time Predictions**: Instant classification output (Heart Disease Detected vs. No Heart Disease Detected) along with predicted risk probability percentage.
- **End-to-End Pipeline**: Model training pipelines with data imputation, feature scaling, and model serialization.

---

## Dataset and Clinical Attributes

The model is trained on the Cleveland Heart Disease dataset (`heart_cleveland_upload.csv`), which includes 13 diagnostic features:

| Feature | Description | Values / Units |
|---|---|---|
| `age` | Age of the patient | Years |
| `sex` | Biological sex | 1 = Male, 0 = Female |
| `cp` | Chest pain type | Categorical (values 1 to 4) |
| `trestbps` | Resting blood pressure | mm Hg (on admission) |
| `chol` | Serum cholesterol | mg/dl |
| `fbs` | Fasting blood sugar > 120 mg/dl | 1 = True, 0 = False |
| `restecg` | Resting electrocardiographic results | Categorical (0, 1, 2) |
| `thalach` | Maximum heart rate achieved | Beats per minute (bpm) |
| `exang` | Exercise-induced angina | 1 = Yes, 0 = No |
| `oldpeak` | ST depression induced by exercise relative to rest | Float |
| `slope` | Slope of the peak exercise ST segment | Categorical (1, 2, 3) |
| `ca` | Number of major vessels colored by fluoroscopy | Integer (0 to 3) |
| `thal` | Thalassemia status | Categorical (3 = normal, 6 = fixed defect, 7 = reversible defect) |

Target variable:
- `condition`: 0 = No Disease, 1 = Heart Disease

---

## Project Structure

```text
Heart_Attack_Predictor/
├── app.py                         # Streamlit web application
├── heart_cleveland_upload.csv     # Cleveland Heart Disease dataset
├── model_training/
│   ├── logistic_regression.py     # Training script for Logistic Regression
│   ├── logistic_regression.pkl    # Serialized Logistic Regression pipeline
│   ├── random_forest.py           # Training script for Random Forest
│   └── random_forest.pkl          # Serialized Random Forest pipeline
├── pyproject.toml                 # Project metadata and dependencies
├── uv.lock                        # Lockfile for reproducible environment
└── README.md                      # Project documentation
```

---

## Tech Stack

- **Language**: Python >= 3.10
- **Web Framework**: Streamlit
- **Machine Learning**: scikit-learn
- **Data Manipulation**: pandas
- **Model Serialization**: joblib
- **Package Manager**: uv (supports standard pip / virtualenv)

---

## Installation and Setup

### Prerequisites

- Python 3.10+ installed on your system.
- Recommended: `uv` package manager (or standard `pip`).

### 1. Clone the Repository

```bash
git clone https://github.com/Vinayak-000/Heart_Disease-Attack_Predictor.git
cd Heart_Disease-Attack_Predictor
```

### 2. Environment Setup

#### Using uv (Recommended)

```bash
# Create virtual environment and install dependencies
uv sync
```

#### Using standard venv and pip

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r pyproject.toml
# Or install dependencies directly:
pip install streamlit scikit-learn pandas joblib
```

---

## Model Training

Pre-trained model artifacts are included in the `model_training/` directory. To retrain the models:

### Train Logistic Regression

```bash
cd model_training
python logistic_regression.py
```

### Train Random Forest Classifier

```bash
cd model_training
python random_forest.py
```

Each script will evaluate the model, output accuracy and classification metrics, and save the updated `.pkl` model file.

---

## Running the Web Application

From the root directory of the project, launch the Streamlit application:

```bash
streamlit run app.py
```

Once started, open your web browser at `http://localhost:8501`.

---

## Disclaimer

This application is developed for educational and demonstration purposes only. It should not be used as a substitute for professional medical advice, clinical diagnosis, or treatment.
