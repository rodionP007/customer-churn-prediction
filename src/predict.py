import pandas as pd
import joblib
from pathlib import Path

def load_model(model_path: str | Path) -> dict:
    """Load the trained model bundle."""
    return joblib.load(model_path)

def validate_features(X: pd.DataFrame, required_features: list[str]) -> None:
    """Check that all required features are present."""

    missing_features = set(required_features) - set(X.columns)

    if missing_features:
        raise ValueError(
            f"Missing features: {sorted(missing_features)}"
        )

def predict(X: pd.DataFrame, model_bundle: dict) -> pd.DataFrame:
    """Predict customer churn probabilities and classes."""

    validate_features(X, model_bundle["features"])

    pipeline = model_bundle["pipeline"]
    threshold = model_bundle["threshold"]

    probabilities = pipeline.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    return pd.DataFrame(
        {
            "churn_probability": probabilities,
            "prediction": predictions
        },
        index=X.index
    )
