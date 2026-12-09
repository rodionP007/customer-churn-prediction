from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.registry import load_registered_model
from api.schemas import CustomerFeatures, PredictionResponse

import pandas as pd

@asynccontextmanager
async def lifespan(app: FastAPI):
    
    app.state.model = load_registered_model()

    print(app.state.model.metadata.get_input_schema())
    print(app.state.model.metadata.get_output_schema())

    try:
        yield
    finally:
        del app.state.model


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(customer: CustomerFeatures):
    data = customer.model_dump()

    X = pd.DataFrame([data])
    X["TotalCharges"] = X["TotalCharges"].astype(str)

    result = app.state.model.predict(X)

    return result.iloc[0].to_dict()