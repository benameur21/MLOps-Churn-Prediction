
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")

client = MlflowClient()


# ===== 1. Find the "experiment-2" run (the weakest model in TP3) =====
runs = mlflow.search_runs(
    experiment_names=["churn-prediction"],
    filter_string="tags.mlflow.runName = 'experiment-2'"
)

if runs.empty:
    raise ValueError("No run found with the specified name.")

run_id = runs.iloc[0]["run_id"]


# ===== 2. Register it: this creates a NEW VERSION of churn-model =====
new_version = mlflow.register_model(
    f"runs:/{run_id}/model",
    "churn-model"
)

print("New version created:", new_version.version)


# ===== 3. Check which version the "champion" alias currently points to =====
current_champion = client.get_model_version_by_alias(
    "churn-model",
    "champion"
)

print("Current champion: version", current_champion.version)


# ===== 4. Move the alias to the new version, then restore it =====
client.set_registered_model_alias(
    "churn-model",
    "champion",
    new_version.version
)

print(
    "After moving: champion -> version",
    client.get_model_version_by_alias("churn-model", "champion").version
)


client.set_registered_model_alias(
    "churn-model",
    "champion",
    current_champion.version
)

print(
    "After restoring: champion -> version",
    client.get_model_version_by_alias("churn-model", "champion").version
)
