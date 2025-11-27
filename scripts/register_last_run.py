import mlflow
from mlflow.tracking import MlflowClient
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import settings

def register_last_run():
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    
    # 1. Get the Challenger (Latest Run)
    experiment = client.get_experiment_by_name(settings.MLFLOW_EXPERIMENT_NAME)
    if not experiment:
        print(f"Experiment '{settings.MLFLOW_EXPERIMENT_NAME}' not found.")
        sys.exit(1)
        
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["attribute.start_time DESC"],
        max_results=1
    )
    
    if not runs:
        print("No runs found.")
        sys.exit(1)
        
    challenger_run = runs[0]
    challenger_run_id = challenger_run.info.run_id
    challenger_metric = challenger_run.data.metrics.get("accuracy", 0.0)
    print(f"🔎 Challenger Run ID: {challenger_run_id}")
    print(f"📊 Challenger Accuracy: {challenger_metric:.4f}")
    
    # 2. Get the Champion (Current Production Model)
    model_name = settings.MODEL_NAME
    champion_version = None
    champion_metric = -1.0
    
    try:
        # Get all versions in Production
        prod_versions = client.get_latest_versions(model_name, stages=[settings.PROD_TAG])
        if prod_versions:
            champion_version = prod_versions[0]
            champion_run_id = champion_version.run_id
            champion_run = client.get_run(champion_run_id)
            champion_metric = champion_run.data.metrics.get("accuracy", 0.0)
            print(f"🏆 Champion Version: {champion_version.version} (Run ID: {champion_run_id})")
            print(f"📊 Champion Accuracy: {champion_metric:.4f}")
        else:
            print("ℹ️ No Champion found (First deployment).")
    except Exception as e:
        # Model might not exist yet
        print(f"ℹ️ Model '{model_name}' not found in registry yet.")

    # 3. Register the Challenger
    print(f"📝 Registering Challenger model from runs:/{challenger_run_id}/model...")
    model_uri = f"runs:/{challenger_run_id}/model"
    model_version = mlflow.register_model(model_uri, model_name)
    
    # 4. Compare and Promote
    if challenger_metric >= champion_metric:
        print(f"✅ PROMOTION APPROVED: Challenger ({challenger_metric:.4f}) >= Champion ({champion_metric:.4f})")
        print(f"🚀 Promoting version {model_version.version} to {settings.PROD_TAG}...")
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage=settings.PROD_TAG
        )
        
        # Optional: Archive the old champion
        if champion_version:
            print(f"📦 Archiving old Champion version {champion_version.version}...")
            client.transition_model_version_stage(
                name=model_name,
                version=champion_version.version,
                stage="Archived"
            )
    else:
        print(f"❌ PROMOTION DENIED: Challenger ({challenger_metric:.4f}) < Champion ({champion_metric:.4f})")
        print(f"Version {model_version.version} will remain in 'None' stage.")

if __name__ == "__main__":
    register_last_run()
