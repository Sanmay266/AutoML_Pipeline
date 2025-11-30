import os
from typing import Literal
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # MLflow
    MLFLOW_TRACKING_URI: str = "sqlite:///mlflow.db"
    MLFLOW_EXPERIMENT_NAME: str = "ml_experiment"
    
    # Model Registry (using aliases instead of deprecated stages)
    MODEL_NAME: str = "ml_model"
    CHAMPION_ALIAS: str = "champion"
    CHALLENGER_ALIAS: str = "challenger"
    
    # Training
    TASK_TYPE: Literal["classification", "regression"] = "classification"
    TARGET_COLUMN: str = "target"
    TEST_SIZE: float = 0.2
    RANDOM_STATE: int = 42
    OPTUNA_TIMEOUT: int = 300
    OPTUNA_TRIALS: int = 100
    
    # Serving
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    MODEL_URI: str | None = None  # If None, loads champion
    
    # Data
    DATA_PATH: str | None = None
    
    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()
