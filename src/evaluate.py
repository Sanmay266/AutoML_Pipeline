"""
Model evaluation with configurable metrics for classification and regression.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.pipeline import Pipeline
import mlflow
import json
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import settings


def get_classification_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Calculate classification metrics."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average='weighted', zero_division=0),
        "recall": recall_score(y_true, y_pred, average='weighted', zero_division=0),
        "f1": f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }
    
    # Add AUC if probabilities available (binary classification)
    if y_proba is not None and len(np.unique(y_true)) == 2:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
        except Exception:
            pass
    
    return metrics


def get_regression_metrics(y_true, y_pred) -> dict:
    """Calculate regression metrics."""
    return {
        "mse": mean_squared_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def evaluate_model(pipeline: Pipeline, X_test, y_test) -> dict:
    """Evaluate model and return metrics based on task type."""
    y_pred = pipeline.predict(X_test)
    
    if settings.TASK_TYPE == "classification":
        y_proba = None
        if hasattr(pipeline, 'predict_proba'):
            try:
                y_proba = pipeline.predict_proba(X_test)
            except Exception:
                pass
        return get_classification_metrics(y_test, y_pred, y_proba)
    else:
        return get_regression_metrics(y_test, y_pred)


def get_primary_metric() -> str:
    """Get the primary metric for optimization."""
    return "f1" if settings.TASK_TYPE == "classification" else "r2"


def get_optimization_direction() -> str:
    """Get Optuna optimization direction."""
    return "maximize"  # Both f1 and r2 should be maximized


def log_feature_importance(pipeline: Pipeline, feature_names: list[str]):
    """Log feature importances to MLflow if available."""
    model = pipeline.named_steps.get('model')
    
    if hasattr(model, 'feature_importances_'):
        # Get transformed feature names (after preprocessing)
        preprocessor = pipeline.named_steps.get('preprocessor')
        if preprocessor:
            try:
                transformed_names = preprocessor.get_feature_names_out()
            except Exception:
                transformed_names = [f"feature_{i}" for i in range(len(model.feature_importances_))]
        else:
            transformed_names = feature_names
        
        importances = dict(zip(
            [str(n) for n in transformed_names],
            model.feature_importances_.tolist()
        ))
        
        # Sort by importance
        importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))
        mlflow.log_dict(importances, "feature_importances.json")
        
        # Log top 10 as metrics for easy comparison
        for i, (name, imp) in enumerate(list(importances.items())[:10]):
            mlflow.log_metric(f"importance_top_{i+1}", imp)
    
    elif hasattr(model, 'coef_'):
        coefs = model.coef_.flatten() if model.coef_.ndim > 1 else model.coef_
        importances = dict(zip(feature_names[:len(coefs)], np.abs(coefs).tolist()))
        mlflow.log_dict(importances, "coefficients.json")
