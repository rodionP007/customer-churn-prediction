import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def prepare_features(X: pd.DataFrame) -> pd.DataFrame:
    """Clean and prepare raw customer features."""

    X = X.copy()

    X["TotalCharges"] = pd.to_numeric(
        X["TotalCharges"],
        errors="coerce"
    )

    X.loc[
        X["tenure"] == 0,
        "TotalCharges"
    ] = 0

    return X

def build_preprocessor(excluded_features: list[str]) -> ColumnTransformer:
    """Build a preprocessing transformer."""
    from .config import (
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES
    )

    numeric_features = [
        feature for feature in NUMERIC_FEATURES
        if feature not in excluded_features
    ]

    categorical_features = [
        feature for feature in CATEGORICAL_FEATURES
        if feature not in excluded_features
    ]

    return ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numeric_features
            ),
            (
                "cat",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore"
                ),
                categorical_features
            )
        ]
    )
