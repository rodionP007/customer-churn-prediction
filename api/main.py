from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.registry import load_registered_model, get_model_version
from api.schemas import CustomerFeatures, PredictionResponse, ModelInfoResponse, BatchPredictionRequest, BatchPredictionResponse

import pandas as pd

@asynccontextmanager
async def lifespan(app: FastAPI):

    version = get_model_version()
    app.state.model = load_registered_model(version=version.version)

    app.state.model_version = version

    try:
        yield
    finally:
        del app.state.model
        del app.state.model_version

app = FastAPI(lifespan=lifespan)


def run_inference(customers: list[CustomerFeatures]) -> list[dict]:
    data = [customer.model_dump() for customer in customers]

    X = pd.DataFrame(data)
    X["TotalCharges"] = X["TotalCharges"].astype(str)

    result = app.state.model.predict(X)

    return result.to_dict(orient="records")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    return run_inference([customer])[0]


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info():
    version = app.state.model_version

    return {
        "name": version.name,
        "version": version.version,
        "run_id": version.run_id,
        "status": version.status
    }

@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(batch: BatchPredictionRequest):
    return {
        "predictions": run_inference(batch.customers)
    }
