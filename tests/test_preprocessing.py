import pandas as pd
import pytest
from src.preprocessing import prepare_features


@pytest.mark.parametrize("value, expected", [
    ("29.85", 29.85),
    ("150.50", 150.50),
    ("0", 0.0),
    ("1000", 1000.0)
])
def test_total_charges_conversion(value, expected):
    X = pd.DataFrame({
        "tenure": [1],
        "TotalCharges": [value]
    })

    result = prepare_features(X)

    assert result["TotalCharges"].iloc[0] == expected


@pytest.mark.parametrize("value", ["abc", "", " ", None])
def test_invalid_total_charges(value):
    X = pd.DataFrame({
        "tenure": [1],
        "TotalCharges": [value]
    })

    result = prepare_features(X)

    assert pd.isna(result["TotalCharges"].iloc[0])

def test_zero_tenure():
    X = pd.DataFrame({
        "tenure": [0, 5],
        "TotalCharges": ["", "150.50"]
    })

    result = prepare_features(X)

    assert result["TotalCharges"].tolist() == [0.0, 150.50]

def test_input_not_modified():
    X = pd.DataFrame({
        "tenure": [0, 5],
        "TotalCharges": ["", "150.50"]
    })

    original = X.copy(deep=True)

    prepare_features(X)

    pd.testing.assert_frame_equal(X, original)