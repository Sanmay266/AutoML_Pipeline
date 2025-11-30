"""Basic model tests."""
import pytest
import pandas as pd
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def test_data_loader():
    """Test data loading."""
    from src.data_loader import load_data, get_train_test_split
    
    df = load_data(n_samples=100)
    assert len(df) == 100
    assert 'target' in df.columns
    
    X_train, X_test, y_train, y_test = get_train_test_split(df)
    assert len(X_train) + len(X_test) == 100


def test_model_factory():
    """Test model creation."""
    from src.model_factory import create_pipeline, get_default_params
    
    params = get_default_params("random_forest")
    pipeline = create_pipeline(
        "random_forest",
        params,
        numeric_cols=["feature_0", "feature_1"],
        categorical_cols=["category"]
    )
    assert pipeline is not None


def test_pipeline_fit_predict():
    """Test full pipeline."""
    from src.data_loader import load_data, get_train_test_split, get_feature_columns
    from src.model_factory import create_pipeline, get_default_params
    from src.evaluate import evaluate_model
    
    df = load_data(n_samples=100)
    X_train, X_test, y_train, y_test = get_train_test_split(df)
    numeric_cols, categorical_cols = get_feature_columns(df)
    
    params = get_default_params("random_forest")
    params["n_estimators"] = 10
    
    pipeline = create_pipeline("random_forest", params, numeric_cols, categorical_cols)
    pipeline.fit(X_train, y_train)
    
    metrics = evaluate_model(pipeline, X_test, y_test)
    assert "accuracy" in metrics or "r2" in metrics
