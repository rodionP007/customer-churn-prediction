import pytest
import pandas as pd

from unittest.mock import Mock, patch
from fastapi.testclient import TestClient
from api.main import app

@pytest.fixture
def client():
    version = Mock()
    version.name = "customer_churn_model"
    version.version = "1"
    version.run_id = "test_run_id"
    version.status = "READY"

    model = Mock()
    model.predict.side_effect = lambda X: pd.DataFrame({ "churn_probability": [0.7] * len(X), "prediction": [1] * len(X)})
    with patch(
        "api.main.get_model_version",
        return_value=version
    ), patch(
        "api.main.load_registered_model",
        return_value=model
    ):
        with TestClient(app) as test_client:
            yield test_client

def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_predict(client, valid_customer):
    response = client.post(
        "/predict",
        json=valid_customer
    )

    assert response.status_code == 200
    assert response.json() == {
        "churn_probability": 0.7,
        "prediction": 1
    }

def test_predict_batch(client, valid_customer):
    response = client.post(
        "/predict/batch",
        json={"customers": [valid_customer] * 3}
    )

    assert response.status_code == 200

    predictions = response.json()["predictions"]

    assert len(predictions) == 3

    assert all(
        prediction == {
            "churn_probability": 0.7,
            "prediction": 1
        }
        for prediction in predictions
    )

def test_invalid_prediction_request(client, valid_customer):
    valid_customer["tenure"] = -1

    response = client.post(
        "/predict",
        json=valid_customer
    )

    assert response.status_code == 422

@pytest.mark.parametrize("size", [0, 1001])
def test_invalid_batch_size(client, valid_customer, size):
    response = client.post(
        "/predict/batch",
        json={"customers": [valid_customer] * size}
    )

    assert response.status_code == 422

def test_prediction_error(client, valid_customer):
    app.state.model.predict.side_effect = RuntimeError(
        "Model error"
    )

    response = client.post(
        "/predict",
        json=valid_customer
    )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Prediction failed"
    }

def test_model_info(client):
    response = client.get("/model/info")

    assert response.status_code == 200
    assert response.json() == {
        "name": "customer_churn_model",
        "version": "1",
        "run_id": "test_run_id",
        "status": "READY"
    }