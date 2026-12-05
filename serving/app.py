from pathlib import Path
import json
import logging
import time
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from serving.schemas import CustomerFeatures, PredictionResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("churn-api")
ARTIFACTS = Path("artifacts")
app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")
model = None
metadata = None

@app.on_event("startup")
def load_artifacts():
    global model, metadata
    try:
        model = joblib.load(ARTIFACTS / "churn_pipeline.joblib")
        metadata = json.loads((ARTIFACTS / "metadata.json").read_text())
    except Exception as exc:
        log.exception("Unable to load model artifacts")
        raise RuntimeError("Model artifacts missing. Run `python -m src.train` first.") from exc

@app.get("/health")
def health():
    return {"status": "ok" if model is not None else "not_ready", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not ready")
    row = pd.DataFrame([payload.model_dump()])
    started = time.perf_counter()
    fallback = False
    try:
        probability = float(model.predict_proba(row)[0, 1])
    except Exception:
        # Graceful degradation: return the training-set churn prior, clearly flagged.
        log.exception("Scoring failed; using training prior fallback")
        probability = float(metadata["fallback_probability"])
        fallback = True
    elapsed_ms = (time.perf_counter() - started) * 1000
    log.info("prediction latency_ms=%.3f fallback=%s", elapsed_ms, fallback)
    threshold = float(metadata["threshold"])
    return PredictionResponse(churn_probability=probability,
        predicted_churn=probability >= threshold, decision_threshold=threshold,
        fallback_used=fallback)
