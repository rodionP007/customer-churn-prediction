
import pandas as pd


def prepare_features(X: pd.DataFrame) -> pd.DataFrame:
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
