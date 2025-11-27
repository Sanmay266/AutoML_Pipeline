import mlflow
import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import settings

def register_latest_model():
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    
    # Get the latest run
    runs = mlflow.search_runs(experiment_names=[settings.MLFLOW_EXPERIMENT_NAME], order_by=["start_time DESC"], max_results=1)
    
    if runs.empty:
        print("No runs found.")
        return
        
    latest_run_id = runs.iloc[0].run_id
    print(f"Latest Run ID: {latest_run_id}")
    
    model_uri = f"runs:/{latest_run_id}/model"
    
    # Register model
    print(f"Registering model {settings.MODEL_NAME}...")
    result = mlflow.register_model(
        model_uri,
        settings.MODEL_NAME
    )
    
    # Transition to Production
    client = mlflow.MlflowClient()
    client.transition_model_version_stage(
        name=settings.MODEL_NAME,
        version=result.version,
        stage="Production",
        archive_existing_versions=True
    )
    
    print(f"Model version {result.version} transitioned to Production.")

if __name__ == "__main__":
    register_latest_model()
