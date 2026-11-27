"""FastAPI inference service for the fraud model.

Run locally from the project root:
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/docs
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "fraud_model.joblib"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("fraud-api")

model_state: dict = {}   # filled once at startup, reused for every request


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model ONCE when the server starts (not on every request)
    bundle = joblib.load(MODEL_PATH)
    model_state.update(bundle)
    logger.info("Loaded fraud model version %s (threshold %.2f)",
                bundle["version"], bundle["threshold"])
    yield
    model_state.clear()


app = FastAPI(title="Fraud Detection API", version="1.0.0", lifespan=lifespan)


class Transaction(BaseModel):
    """Input schema: same raw columns the model was trained on."""
    amount: float = Field(..., gt=0, description="Transaction amount in $")
    hour: int = Field(..., ge=0, le=23)
    merchant_category: str = Field(..., examples=["electronics"])
    distance_from_home_km: float | None = Field(None, ge=0)     # optional: model imputes
    is_foreign: Literal[0, 1]
    card_present: Literal[0, 1]
    txn_count_24h: int = Field(..., ge=0)
    customer_age: float | None = Field(None, ge=18, le=120)     # optional: model imputes
    account_age_days: int = Field(..., ge=0)

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "amount": 850.0, "hour": 2, "merchant_category": "electronics",
        "distance_from_home_km": 120.0, "is_foreign": 1, "card_present": 0,
        "txn_count_24h": 9, "customer_age": 34, "account_age_days": 45,
    }]})


class Prediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())   # allow a field called model_version
    fraud_probability: float
    is_fraud: bool
    threshold: float
    model_version: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok",
            "model_loaded": "pipeline" in model_state,
            "model_version": model_state.get("version")}


@app.post("/predict", response_model=Prediction)
def predict(txn: Transaction) -> Prediction:
    if "pipeline" not in model_state:
        raise HTTPException(status_code=503, detail="Model not loaded")

    X = pd.DataFrame([txn.model_dump()])                    # one-row table, same columns as training
    proba = float(model_state["pipeline"].predict_proba(X)[:, 1][0])
    threshold = model_state["threshold"]

    # Simple monitoring hook: log every prediction so we can watch for drift later
    logger.info("prediction category=%s amount=%.2f proba=%.4f",
                txn.merchant_category, txn.amount, proba)

    return Prediction(fraud_probability=round(proba, 4),
                      is_fraud=proba >= threshold,
                      threshold=threshold,
                      model_version=model_state["version"])
