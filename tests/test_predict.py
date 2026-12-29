import numpy as np
import pandas as pd
import pytest

from unittest.mock import Mock
from src.predict import predict

@pytest.fixture
def model_bundle():
    pipeline = Mock()

    pipeline.predict_proba.return_value = np.array([
        [0.8, 0.2],
        [0.67, 0.33],
        [0.1, 0.9]
    ])

    return {
        "pipeline": pipeline,
        "threshold": 0.33,
        "features": ["tenure"]
    }

def test_prediction_threshold(model_bundle):
    X = pd.DataFrame({
        "tenure": [1, 5, 10]
    })

    result = predict(X, model_bundle)

    assert result["prediction"].tolist() == [0, 1, 1]

def test_prediction_probabilities(model_bundle):
    X = pd.DataFrame({"tenure": [1, 5, 10]})

    result = predict(X, model_bundle)

    assert result["churn_probability"].tolist() == pytest.approx(
        [0.2, 0.33, 0.9]
    )

def test_prediction_index(model_bundle):
    X = pd.DataFrame(
        {"tenure": [1, 5, 10]},
        index=[10, 20, 30]
    )

    result = predict(X, model_bundle)

    assert result.index.tolist() == [10, 20, 30]