
# ===== 1. Import the libraries =====
import mlflow  # Main MLflow module
from mlflow import MlflowClient  # Client used to manage the Model Registry


# ===== 2. Connect to the same database used in TP3 =====
# This is the mlflow.db file in the current directory, containing all our runs
mlflow.set_tracking_uri("sqlite:///mlflow.db")


# ===== 3. Find the best run (same logic as in TP3) =====
runs = mlflow.search_runs(
    experiment_names=["churn-prediction"],
    order_by=["metrics.f1 DESC"]  # Sort by descending F1-score: best run first
)

best = runs.iloc[0]  # First row = best run
run_id = best["run_id"]  # Its unique identifier

print(
    "Best run:", best["tags.mlflow.runName"],
    "| ID:", run_id[:8], "..."
)


# ===== 4. Register the model from this run in the Model Registry =====
# "runs:/<id>/model" refers to the 'model' artifact of this run
# "churn-model" is the model name in the registry (created if it does not exist)
result = mlflow.register_model(
    f"runs:/{run_id}/model",
    "churn-model"
)

print("Model registered: churn-model | Version", result.version)


# ===== 5. Set the "champion" alias for this version =====
client = MlflowClient()

client.set_registered_model_alias(
    "churn-model",
    "champion",
    result.version
)

print("Alias 'champion' -> Version", result.version)
