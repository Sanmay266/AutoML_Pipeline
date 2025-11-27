from prefect import flow, task
import mlflow
import pandas as pd
import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import settings
from src.train import load_dataset, get_train_test_split, create_pipeline, fit_model, evaluate_model
from src.data_loader import load_data # Direct import if needed, but we use the wrapper in train.py

# Define Tasks
@task(name="Load Data", retries=3, retry_delay_seconds=5)
def task_load_data(n_samples: int):
    return load_dataset(n_samples)

@task(name="Split Data")
def task_split_data(df: pd.DataFrame):
    return get_train_test_split(df)

@task(name="Train Model")
def task_train_model(X_train, y_train, params):
    pipeline = create_pipeline(params)
    return fit_model(pipeline, X_train, y_train)

@task(name="Evaluate Model")
def task_evaluate_model(pipeline, X_test, y_test):
    return evaluate_model(pipeline, X_test, y_test)

@task(name="Log to MLflow")
def task_log_mlflow(pipeline, metrics, params):
    # We need to handle the MLflow run context carefully within tasks
    # Or we can do it all in the flow. 
    # For simplicity, let's log everything at the end or pass the run_id.
    # However, MLflow isn't thread-safe with Prefect's concurrent execution by default.
    # We'll use the standard client for logging artifacts to an existing run.
    
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
    
    with mlflow.start_run() as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipeline, "model")
        return run.info.run_id

@flow(name="AutoML Training Flow")
def training_flow(n_samples: int = 1000, n_estimators: int = 100):
    # 1. Load
    df = task_load_data(n_samples)
    
    # 2. Split
    X_train, X_test, y_train, y_test = task_split_data(df)
    
    # 3. Train
    # For this flow, we'll skip the complex Optuna step inside the flow 
    # and just train a model with given params to demonstrate the pipeline.
    # (Integrating Optuna + Prefect is possible but adds complexity).
    params = {
        "n_estimators": n_estimators,
        "max_depth": 10,
        "min_samples_split": 5,
        "random_state": 42
    }
    
    pipeline = task_train_model(X_train, y_train, params)
    
    # 4. Evaluate
    metrics = task_evaluate_model(pipeline, X_test, y_test)
    
    # 5. Log
    run_id = task_log_mlflow(pipeline, metrics, params)
    
    print(f"Flow complete. MLflow Run ID: {run_id}")

if __name__ == "__main__":
    training_flow()
