import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # MLflow Configuration
    MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    MLFLOW_EXPERIMENT_NAME: str = os.getenv("MLFLOW_EXPERIMENT_NAME", "automl_pipeline")
    
    # Model Registry Configuration
    MODEL_NAME: str = os.getenv("MODEL_NAME", "automl_model")
    STAGING_TAG: str = "Staging"
    PROD_TAG: str = "Production"

    # Serving Configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    class Config:
        env_file = ".env"

settings = Settings()
