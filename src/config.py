from pathlib import Path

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
    / "churn_random_forest.joblib"
)

# Dataset configuration
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

# Training configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2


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

MODEL_PARAMS = {
    "n_estimators": 500,
    "max_depth": 10,
    "min_samples_leaf": 10,
    "n_jobs": -1
}