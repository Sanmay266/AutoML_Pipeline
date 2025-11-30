"""
Training script with Optuna hyperparameter optimization.
"""
import argparse
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import mlflow.data
from mlflow.data.pandas_dataset import PandasDataset
import optuna
from optuna.integration.mlflow import MLflowCallback
import pandas as pd
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import settings
from src.data_loader import load_data, get_train_test_split, get_feature_columns
from src.model_factory import create_pipeline, get_search_space, get_models, get_default_params
from src.evaluate import evaluate_model, get_primary_metric, get_optimization_direction, log_feature_importance


def objective(
    trial: optuna.Trial,
    X_train, y_train, X_test, y_test,
    numeric_cols: list[str],
    categorical_cols: list[str]
) -> float:
    """Optuna objective function with model selection."""
    # Select model type
    model_name = trial.suggest_categorical("model", list(get_models().keys()))
    
    # Get hyperparameters for selected model
    params = get_search_space(trial, model_name)
    
    # Create and train pipeline
    pipeline = create_pipeline(model_name, params, numeric_cols, categorical_cols)
    pipeline.fit(X_train, y_train)
    
    # Evaluate
    metrics = evaluate_model(pipeline, X_test, y_test)
    primary_metric = get_primary_metric()
    
    return metrics[primary_metric]


def train(
    n_samples: int = 1000,
    smoke_test: bool = False,
    timeout_seconds: int | None = None,
    n_trials: int | None = None,
    model_name: str | None = None,
):
    """
    Main training function.
    
    Args:
        n_samples: Number of samples (for synthetic data)
        smoke_test: Quick test with minimal tuning
        timeout_seconds: Optuna timeout
        n_trials: Max Optuna trials
        model_name: Force specific model (skip model selection)
    """
    timeout_seconds = timeout_seconds or settings.OPTUNA_TIMEOUT
    n_trials = n_trials or settings.OPTUNA_TRIALS
    
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
    
    # Load data
    print(f"📊 Loading data...")
    df = load_data(n_samples=n_samples if settings.DATA_PATH is None else None)
    X_train, X_test, y_train, y_test = get_train_test_split(df)
    numeric_cols, categorical_cols = get_feature_columns(df)
    
    print(f"   Train: {len(X_train)}, Test: {len(X_test)}")
    print(f"   Features: {len(numeric_cols)} numeric, {len(categorical_cols)} categorical")
    
    with mlflow.start_run() as run:
        print(f"🚀 MLflow Run: {run.info.run_id}")
        
        # Log dataset
        dataset = mlflow.data.from_pandas(df, source=settings.DATA_PATH or "synthetic")
        mlflow.log_input(dataset, context="training")
        
        # Log data info
        mlflow.log_params({
            "n_samples": len(df),
            "n_features": len(numeric_cols) + len(categorical_cols),
            "task_type": settings.TASK_TYPE,
        })
        
        if smoke_test:
            # Quick test - use defaults
            print("🔥 Smoke test mode - using default parameters")
            model_name = model_name or "random_forest"
            best_params = get_default_params(model_name)
            best_params["n_estimators"] = 10  # Minimal for speed
        else:
            # Optuna optimization
            print(f"🔍 Starting Optuna optimization (timeout={timeout_seconds}s, trials={n_trials})")
            
            study = optuna.create_study(direction=get_optimization_direction())
            study.optimize(
                lambda trial: objective(
                    trial, X_train, y_train, X_test, y_test,
                    numeric_cols, categorical_cols
                ),
                timeout=timeout_seconds,
                n_trials=n_trials,
                show_progress_bar=True,
            )
            
            best_params = study.best_params
            model_name = best_params.pop("model")
            
            print(f"✅ Best model: {model_name}")
            print(f"✅ Best params: {best_params}")
            print(f"✅ Best score: {study.best_value:.4f}")
            
            # Log Optuna results
            mlflow.log_params({"best_model": model_name, **best_params})
            mlflow.log_metric("optuna_best_value", study.best_value)
            mlflow.log_metric("optuna_n_trials", len(study.trials))
        
        # Train final model
        print(f"🏋️ Training final model...")
        pipeline = create_pipeline(model_name, best_params, numeric_cols, categorical_cols)
        pipeline.fit(X_train, y_train)
        
        # Evaluate
        metrics = evaluate_model(pipeline, X_test, y_test)
        mlflow.log_metrics(metrics)
        print(f"📈 Metrics: {metrics}")
        
        # Log feature importance
        log_feature_importance(pipeline, list(X_train.columns))
        
        # Log model with signature
        signature = infer_signature(X_train, pipeline.predict(X_train))
        mlflow.sklearn.log_model(
            pipeline,
            "model",
            signature=signature,
            registered_model_name=None,  # Register separately
        )
        
        print(f"✅ Training complete! Run ID: {run.info.run_id}")
        return run.info.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ML model")
    parser.add_argument("--smoke", action="store_true", help="Quick smoke test")
    parser.add_argument("--samples", type=int, default=1000, help="Number of samples")
    parser.add_argument("--timeout", type=int, help="Optuna timeout in seconds")
    parser.add_argument("--trials", type=int, help="Max Optuna trials")
    parser.add_argument("--model", type=str, help="Force specific model")
    args = parser.parse_args()
    
    train(
        n_samples=args.samples,
        smoke_test=args.smoke,
        timeout_seconds=args.timeout,
        n_trials=args.trials,
        model_name=args.model,
    )
