import pandas as pd
import joblib

from .config import MODEL_PATH, FEATURE_COLUMNS

def load_model() -> dict:
    """Load the trained model bundle."""

    return joblib.load(MODEL_PATH)

def validate_features(X: pd.DataFrame) -> None:
    """Check that all required features are present."""

    missing_features = set(FEATURE_COLUMNS) - set(X.columns)

    if missing_features:
        raise ValueError(
            f"Missing features: {sorted(missing_features)}"
        )

def predict(X: pd.DataFrame, model_bundle: dict) -> pd.DataFrame:
    """Predict customer churn probabilities and classes."""

    validate_features(X)

    pipeline = model_bundle["pipeline"]
    threshold = model_bundle["threshold"]

    probabilities = pipeline.predict_proba(X)[0:, 1]
    predictions = (probabilities >= threshold).astype(int)

    return pd.DataFrame(
        {
            "churn_probability": probabilities,
            "prediction": predictions
        },
        index=X.index
    )
