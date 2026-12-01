
import mlflow
import mlflow.sklearn  # Used to reload a scikit-learn model
import pandas as pd


# ===== 1. Find the best run (same logic as read_runs.py) =====
runs = mlflow.search_runs(
    experiment_names=["churn-prediction"],
    order_by=["metrics.f1 DESC"]
)

run_id = runs.iloc[0]["run_id"]  # ID of the best run


# ===== 2. Reload the model =====
# "runs:/<id>/model" refers to the 'model' artifact of this run
model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")

print("Model reloaded:", type(model).__name__)
print("Number of expected features:", model.n_features_in_)


# ===== 3. Create a new customer (choose any values) =====
# Subscription columns have already been converted into Boolean values:
# Here: Standard subscription (Premium = False)
client = pd.DataFrame([{
    "age": 35,
    "salaire": 2500,
    "anciennete": 1,
    "consommation": 10,
    "abonnement_Premium": False,
    "abonnement_Standard": True
}])


# ===== 4. Keep only the features expected by the model, in the correct order =====
# Depending on the selected run, the salary feature may or may not be used
client = client[list(model.feature_names_in_)]


# ===== 5. Make a prediction: 1 = customer leaves, 0 = customer stays =====
print(
    "Will the customer leave? ->",
    "YES" if model.predict(client)[0] == 1 else "NO"
)
