import mlflow

from src.config import (
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME
)
from importlib.metadata import version

import matplotlib.pyplot as plt

from mlflow.models import infer_signature

from src.model import ChurnModel
from src.config import BASE_DIR


def setup_tracking():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)


def log_parameters(params: dict):
    mlflow.log_params(params)


def log_metrics(metrics: dict):
    for name, value in metrics.items():
        if isinstance(value, (int, float)):
            mlflow.log_metric(name, value)


def log_artifact(path):
    mlflow.log_artifact(str(path))

def log_figure(fig, artifact_file: str):
    try:
        mlflow.log_figure(fig, artifact_file)
    finally:
        plt.close(fig)

def log_model(model_bundle, X_sample):
    model = ChurnModel(model_bundle)

    predictions = model.predict(None, X_sample)

    signature = infer_signature(X_sample, predictions)

    model_info = mlflow.pyfunc.log_model(
        name="churn_model",
        python_model=model,
        signature=signature,
        input_example=X_sample.head(5),
        infer_code_paths=True,
        pip_requirements=[
            f"mlflow=={version('mlflow')}",
            f"cloudpickle=={version('cloudpickle')}",
            f"scikit-learn=={version('scikit-learn')}",
            f"catboost=={version('catboost')}",
            f"pandas=={version('pandas')}",
            f"numpy=={version('numpy')}",
            f"scipy=={version('scipy')}",
            f"joblib=={version('joblib')}"
        ]
    )

    return model_info