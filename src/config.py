from pathlib import Path
import json
import os
# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "churn_catboost.joblib"
)

MODEL_CONFIG_PATH = (
    BASE_DIR
    / "reports"
    / "best_model_config.json"
)


# Dataset configuration
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

# Training configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2
CLASSIFICATION_THRESHOLD = 0.33

NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

with MODEL_CONFIG_PATH.open("r", encoding="utf-8") as file:
    MODEL_CONFIG = json.load(file)

MODEL_NAME = MODEL_CONFIG["model_name"]
MODEL_PARAMS = MODEL_CONFIG["model_params"]
EXCLUDED_FEATURES = MODEL_CONFIG["excluded_features"]


MODEL_FEATURE_COLUMNS = [
    feature for feature in FEATURE_COLUMNS
    if feature not in EXCLUDED_FEATURES
]

# MLflow configuration
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

MLFLOW_EXPERIMENT_NAME = "customer_churn_prediction"

REGISTERED_MODEL_NAME = "customer_churn_model"
MODEL_ALIAS = "champion"