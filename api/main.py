from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.registry import load_registered_model, get_model_version
from api.schemas import CustomerFeatures, PredictionResponse, ModelInfoResponse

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


@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    data = customer.model_dump()

    X = pd.DataFrame([data])
    X["TotalCharges"] = X["TotalCharges"].astype(str)

    result = app.state.model.predict(X)

    return result.iloc[0].to_dict()


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info():
    version = app.state.model_version

    return {
        "name": version.name,
        "version": version.version,
        "run_id": version.run_id,
        "status": version.status
    }