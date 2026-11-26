import pandas as pd

from .config import NUMERIC_FEATURES, CATEGORICAL_FEATURES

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

def build_preprocessor() -> ColumnTransformer:
    """Build a preprocessing transformer."""

    return ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                NUMERIC_FEATURES
            ),
            (
                "cat",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore"
                ),
                CATEGORICAL_FEATURES
            )
        ]
    )


