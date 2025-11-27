import os
import pandas as pd
import mlflow.pyfunc
from fastapi import FastAPI, HTTPException, Request
from contextlib import asynccontextmanager
from typing import List, Dict, Any
import sys
import time
import json
import logging
from datetime import datetime

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import settings

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("monitoring")
logger.setLevel(logging.INFO)
# Clear existing handlers to avoid duplicates during reload
if logger.hasHandlers():
    logger.handlers.clear()

file_handler = logging.FileHandler("monitoring_logs.jsonl")
file_handler.setFormatter(logging.Formatter('%(message)s'))
logger.addHandler(file_handler)

# Global model variable
model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager to load the model on startup.
    """
    global model
    # Allow overriding the model URI via env var (useful for baking model into image)
    # Default to loading from the Registry (Production stage)
    default_uri = f"models:/{settings.MODEL_NAME}/{settings.PROD_TAG}"
    model_uri = os.getenv("MODEL_URI", default_uri)
    
    print(f"Attempting to load model from: {model_uri}")
    print(f"Tracking URI: {settings.MLFLOW_TRACKING_URI}")
    
    try:
        # Set tracking URI just in case it's needed for remote registry
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        model = mlflow.pyfunc.load_model(model_uri)
        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("Server will start, but /predict will fail until a model is loaded.")
    
    yield
    
    # Cleanup
    model = None

app = FastAPI(title="AutoML Model Server", lifespan=lifespan)

@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    """
    Middleware to log requests and responses for monitoring.
    """
    start_time = time.time()
    
    # Process the request
    response = await call_next(request)
    
    # Calculate latency
    latency = time.time() - start_time
    
    # We only care about logging predictions
    if request.url.path == "/predict" and response.status_code == 200:
        # Note: Reading the request body in middleware can be tricky because it consumes the stream.
        # For a production system, we'd use a background task or a more robust way to capture this.
        # Here, we'll log the fact that a prediction happened and the latency.
        # To log the actual data, it's safer to do it inside the endpoint handler.
        pass
        
    return response

@app.get("/health")
def health_check():
    """
    Health check endpoint. Returns 503 if model is not loaded.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy", "model_name": settings.MODEL_NAME}

@app.post("/predict")
async def predict(data: List[Dict[str, Any]]):
    """
    Prediction endpoint.
    Accepts a list of feature dictionaries (records).
    Returns a list of predictions.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    start_time = time.time()
    
    try:
        # Convert input list of dicts to DataFrame
        # This handles generic inputs as long as keys match feature names
        df = pd.DataFrame(data)
        
        # Make prediction
        predictions = model.predict(df)
        prediction_list = predictions.tolist()
        
        # --- MONITORING LOGGING ---
        latency = time.time() - start_time
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "inputs": data, # Log the raw input
            "predictions": prediction_list,
            "latency_seconds": latency,
            "model_version": settings.PROD_TAG # Or fetch actual version from model metadata
        }
        # Log as JSON line
        logger.info(json.dumps(log_entry))
        # --------------------------
        
        # Return as list
        return {"predictions": prediction_list}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.HOST, port=settings.PORT)
