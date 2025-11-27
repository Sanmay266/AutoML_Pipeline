import argparse
import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import settings
from src.data_loader import load_data, get_train_test_split

def load_dataset(n_samples=1000):
    """
    Loads the dataset.
    """
    print(f"Loading data (n_samples={n_samples})...")
    df = load_data(n_samples=n_samples)
    return df

def create_pipeline(params):
    """
    Creates a Scikit-Learn Pipeline with preprocessing and model.
    """
    # Define preprocessing for numeric and categorical columns
    # We assume features starting with 'feature_' are numeric, 'category' is categorical
    # In a real scenario, we might pass the schema explicitly.
    
    # Note: We need to know which columns are which. 
    # For this synthetic dataset, we know 'category' is the only cat column.
    
    categorical_features = ['category']
    # We'll identify numeric features dynamically during fit, or just assume everything else is numeric.
    # For simplicity in this factory, let's define the transformer.
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), [f'feature_{i}' for i in range(20)]), # Assuming 20 features from data_loader default
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ]
    )
    
    clf = RandomForestClassifier(**params)
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', clf)
    ])
    
    return pipeline

def fit_model(pipeline, X_train, y_train):
    """
    Fits the pipeline to the training data.
    """
    print("Training model...")
    pipeline.fit(X_train, y_train)
    return pipeline

def evaluate_model(pipeline, X_test, y_test):
    """
    Evaluates the model and returns metrics.
    """
    print("Evaluating model...")
    y_pred = pipeline.predict(X_test)
    
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average='weighted'),
        "recall": recall_score(y_test, y_pred, average='weighted'),
        "f1": f1_score(y_test, y_pred, average='weighted')
    }
    
    print(f"Metrics: {metrics}")
    return metrics

def objective(trial, X_train, y_train, X_test, y_test):
    """
    Optuna objective function.
    """
    param = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
        "random_state": 42
    }
    
    # Create pipeline with these params
    pipeline = create_pipeline(param)
    
    # Fit
    pipeline.fit(X_train, y_train)
    
    # Predict
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return accuracy

def train(smoke_test=False, timeout_seconds=60):
    """
    Legacy entry point for script execution (kept for backward compatibility if needed, 
    but we will primarily use the Prefect flow).
    """
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run() as run:
        print(f"Starting run: {run.info.run_id}")
        
        # 1. Load
        n_samples = 100 if smoke_test else 1000
        df = load_dataset(n_samples)
        X_train, X_test, y_train, y_test = get_train_test_split(df)
        
        # 2. Tune
        if smoke_test:
            best_params = {"n_estimators": 10, "max_depth": 5, "random_state": 42}
        else:
            study = optuna.create_study(direction="maximize")
            study.optimize(
                lambda trial: objective(trial, X_train, y_train, X_test, y_test),
                timeout=timeout_seconds
            )
            best_params = study.best_params
            best_params["random_state"] = 42
        
        mlflow.log_params(best_params)
        
        # 3. Train Final
        pipeline = create_pipeline(best_params)
        pipeline = fit_model(pipeline, X_train, y_train)
        
        # 4. Evaluate
        metrics = evaluate_model(pipeline, X_test, y_test)
        mlflow.log_metrics(metrics)
        
        # 5. Log Model
        mlflow.sklearn.log_model(pipeline, "model")
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run a quick smoke test")
    parser.add_argument("--timeout", type=int, default=60, help="Optuna timeout in seconds")
    args = parser.parse_args()
    
    train(smoke_test=args.smoke, timeout_seconds=args.timeout)
