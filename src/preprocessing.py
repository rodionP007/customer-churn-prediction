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

def build_preprocessor(numeric_features: list[str], categorical_features: list[str], excluded_features: list[str]) -> ColumnTransformer:
    """Build a preprocessing transformer."""
    

    numeric_features = [
        feature for feature in numeric_features
        if feature not in excluded_features
    ]

    categorical_features = [
        feature for feature in categorical_features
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
