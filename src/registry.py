import mlflow
from mlflow import MlflowClient

from src.config import (
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    MODEL_ALIAS
)

def register_model(model_uri: str):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    return mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)

def set_model_alias(version: str, alias: str=MODEL_ALIAS):
    
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    client.set_registered_model_alias(name=REGISTERED_MODEL_NAME, alias=alias, version=version)

def get_model_version(alias: str = MODEL_ALIAS):

    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    return client.get_model_version_by_alias(name=REGISTERED_MODEL_NAME, alias=alias)

def load_registered_model(alias: str = MODEL_ALIAS, version: str | None = None):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    if version is not None:
        model_uri = f"models:/{REGISTERED_MODEL_NAME}/{version}"
    else:
        model_uri = f"models:/{REGISTERED_MODEL_NAME}@{alias}"

    return mlflow.pyfunc.load_model(model_uri)