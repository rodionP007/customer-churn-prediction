from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator
from api.metrics import PREDICTIONS_TOTAL, INFERENCE_DURATION

from src.registry import load_registered_model, get_model_version
from api.schemas import CustomerFeatures, PredictionResponse, ModelInfoResponse, BatchPredictionRequest, BatchPredictionResponse

import pandas as pd
import logging
from time import perf_counter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting application")

    start_time = perf_counter()

    version = get_model_version()

    logger.info(
        "Loading model: %s, version: %s",
        version.name,
        version.version
    )

    app.state.model = load_registered_model(
        version=version.version
    )
    app.state.model_version = version

    elapsed_time = perf_counter() - start_time

    logger.info(
        "Model loaded successfully in %.3f seconds",
        elapsed_time
    )

    try:
        yield
    finally:
        del app.state.model
        del app.state.model_version

        logger.info("Model released")
        logger.info("Application stopped")


app = FastAPI(lifespan=lifespan)
Instrumentator().instrument(app).expose(app)

def run_inference(customers: list[CustomerFeatures]) -> list[dict]:
    
    start_time = perf_counter()

    logger.info(
        "Inference started: customers=%d, model_version=%s",
        len(customers),
        app.state.model_version.version
    )
    
    try:
        data = [customer.model_dump() for customer in customers]

        X = pd.DataFrame(data)
        X["TotalCharges"] = X["TotalCharges"].astype(str)

        with INFERENCE_DURATION.time():
            result = app.state.model.predict(X)

        predictions = result.to_dict(orient="records")

        for prediction in predictions:
            PREDICTIONS_TOTAL.labels(
                prediction=str(prediction["prediction"])
            ).inc()
    except Exception:
        logger.exception("Inference failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )
    
    elapsed_time = perf_counter() - start_time

    logger.info(
        "Inference completed: customers=%d, duration=%.3f seconds",
        len(customers),
        elapsed_time
    )

    return predictions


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
