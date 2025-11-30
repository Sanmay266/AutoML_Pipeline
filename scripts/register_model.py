"""
Model registration with champion/challenger comparison.
Uses MLflow model aliases (not deprecated stages).
"""
import argparse
import mlflow
from mlflow.tracking import MlflowClient
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import settings
from src.evaluate import get_primary_metric


def get_latest_run() -> tuple[str, float]:
    """Get the latest run ID and its primary metric."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name(settings.MLFLOW_EXPERIMENT_NAME)
    
    if not experiment:
        raise ValueError(f"Experiment '{settings.MLFLOW_EXPERIMENT_NAME}' not found")
    
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["attribute.start_time DESC"],
        max_results=1
    )
    
    if not runs:
        raise ValueError("No runs found")
    
    run = runs[0]
    metric = run.data.metrics.get(get_primary_metric(), 0.0)
    return run.info.run_id, metric


def get_champion_metric() -> tuple[str | None, float]:
    """Get current champion version and metric."""
    client = MlflowClient()
    
    try:
        # Get model version with champion alias
        version = client.get_model_version_by_alias(settings.MODEL_NAME, settings.CHAMPION_ALIAS)
        run = client.get_run(version.run_id)
        metric = run.data.metrics.get(get_primary_metric(), 0.0)
        return version.version, metric
    except Exception:
        return None, -float('inf')


def register_model(run_id: str, force: bool = False):
    """Register model and optionally promote to champion."""
    client = MlflowClient()
    primary_metric = get_primary_metric()
    
    # Get challenger info
    challenger_run = client.get_run(run_id)
    challenger_metric = challenger_run.data.metrics.get(primary_metric, 0.0)
    
    print(f"🔍 Challenger Run: {run_id}")
    print(f"📊 Challenger {primary_metric}: {challenger_metric:.4f}")
    
    # Get champion info
    champion_version, champion_metric = get_champion_metric()
    if champion_version:
        print(f"🏆 Champion Version: {champion_version}")
        print(f"📊 Champion {primary_metric}: {champion_metric:.4f}")
    else:
        print("ℹ️  No current champion (first deployment)")
    
    # Register the model
    model_uri = f"runs:/{run_id}/model"
    print(f"\n📝 Registering model from {model_uri}...")
    
    result = mlflow.register_model(model_uri, settings.MODEL_NAME)
    new_version = result.version
    print(f"✅ Registered as version {new_version}")
    
    # Set challenger alias
    client.set_registered_model_alias(settings.MODEL_NAME, settings.CHALLENGER_ALIAS, new_version)
    print(f"🏷️  Set '{settings.CHALLENGER_ALIAS}' alias to version {new_version}")
    
    # Compare and promote
    should_promote = force or challenger_metric >= champion_metric
    
    if should_promote:
        print(f"\n🚀 PROMOTING to champion!")
        if not force:
            print(f"   Reason: {challenger_metric:.4f} >= {champion_metric:.4f}")
        else:
            print(f"   Reason: --force flag")
        
        client.set_registered_model_alias(settings.MODEL_NAME, settings.CHAMPION_ALIAS, new_version)
        print(f"🏷️  Set '{settings.CHAMPION_ALIAS}' alias to version {new_version}")
    else:
        print(f"\n❌ NOT promoting")
        print(f"   Reason: {challenger_metric:.4f} < {champion_metric:.4f}")
        print(f"   Version {new_version} remains as '{settings.CHALLENGER_ALIAS}'")
    
    return new_version, should_promote


def main():
    parser = argparse.ArgumentParser(description="Register and promote ML models")
    parser.add_argument("--run-id", type=str, help="Specific run ID (default: latest)")
    parser.add_argument("--force", action="store_true", help="Force promotion regardless of metrics")
    args = parser.parse_args()
    
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    
    if args.run_id:
        run_id = args.run_id
        # Get metric for this run
        client = MlflowClient()
        run = client.get_run(run_id)
        metric = run.data.metrics.get(get_primary_metric(), 0.0)
    else:
        run_id, metric = get_latest_run()
    
    register_model(run_id, force=args.force)


if __name__ == "__main__":
    main()
