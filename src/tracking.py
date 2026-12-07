import mlflow

from src.config import (
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME
)

import matplotlib.pyplot as plt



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