"""
FastAPI inference server with monitoring and health checks.
"""
import os
import time
import json
import logging
from datetime import datetime
from typing import Any
from contextlib import asynccontextmanager

import pandas as pd
import mlflow.pyfunc
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import settings

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("inference")

# Monitoring logger (JSON lines)
monitor_logger = logging.getLogger("monitoring")
monitor_logger.setLevel(logging.INFO)
if not monitor_logger.handlers:
    handler = logging.FileHandler("monitoring_logs.jsonl")
    handler.setFormatter(logging.Formatter('%(message)s'))
    monitor_logger.addHandler(handler)

# Global model
model = None
model_info = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    global model, model_info
    
    # Determine model URI
    if settings.MODEL_URI:
        model_uri = settings.MODEL_URI
    else:
        model_uri = f"models:/{settings.MODEL_NAME}@{settings.CHAMPION_ALIAS}"
    
    logger.info(f"Loading model from: {model_uri}")
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    
    try:
        model = mlflow.pyfunc.load_model(model_uri)
        model_info = {
            "uri": model_uri,
            "loaded_at": datetime.now().isoformat(),
        }
        logger.info("✅ Model loaded successfully")
    except Exception as e:
        logger.error(f"❌ Failed to load model: {e}")
        logger.info("Server starting without model - /predict will return 503")
    
    yield
    model = None


app = FastAPI(
    title="ML Model Server",
    description="Production ML inference API",
    lifespan=lifespan
)


class PredictionRequest(BaseModel):
    """Flexible prediction request - accepts list of feature dicts."""
    data: list[dict[str, Any]]
    
    class Config:
        json_schema_extra = {
            "example": {
                "data": [{"feature_0": 1.0, "feature_1": 0.5, "category": "A"}]
            }
        }


class PredictionResponse(BaseModel):
    predictions: list[Any]
    latency_ms: float


@app.get("/health")
def health():
    """Health check endpoint."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "status": "healthy",
        "model": settings.MODEL_NAME,
        "model_info": model_info,
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/ready")
def ready():
    """Readiness probe - returns 200 only when model is loaded."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    return {"ready": True}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Make predictions.
    
    Accepts a list of feature dictionaries.
    Returns predictions and latency.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    start = time.time()
    
    try:
        df = pd.DataFrame(request.data)
        predictions = model.predict(df).tolist()
        latency_ms = (time.time() - start) * 1000
        
        # Log for monitoring
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "n_samples": len(request.data),
            "latency_ms": latency_ms,
            "inputs": request.data,
            "predictions": predictions,
        }
        monitor_logger.info(json.dumps(log_entry))
        
        return PredictionResponse(predictions=predictions, latency_ms=latency_ms)
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/model/info")
def model_metadata():
    """Get model metadata."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    info = {"model_name": settings.MODEL_NAME, **model_info}
    
    # Try to get signature
    if hasattr(model, 'metadata') and model.metadata:
        if hasattr(model.metadata, 'signature') and model.metadata.signature:
            sig = model.metadata.signature
            info["input_schema"] = str(sig.inputs) if sig.inputs else None
            info["output_schema"] = str(sig.outputs) if sig.outputs else None
    
    return info


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.HOST, port=settings.PORT)
