
import mlflow
import mlflow.sklearn  # Used to reload a scikit-learn model
import pandas as pd


# Connect to the same database used in TP3
mlflow.set_tracking_uri("sqlite:///mlflow.db")


# ===== 1. Load the champion model using its alias =====
# We do not need to know the version or run ID
model = mlflow.sklearn.load_model("models:/churn-model@champion")

print("Model loaded:", type(model).__name__)
print("Expected features:", list(model.feature_names_in_))


# ===== 2. Create a new customer (choose any values) =====
# Subscription columns have already been converted into 0/1:
# Here, the customer has a Standard subscription
client = pd.DataFrame([{
    "age": 35,
    "salaire": 2500,
    "anciennete": 1,
    "consommation": 10,
    "abonnement_Premium": False,
    "abonnement_Standard": True
}])


# ===== 3. Keep only the features expected by the model, in the correct order =====
client = client[list(model.feature_names_in_)]


# ===== 4. Make a prediction: 1 = customer leaves, 0 = customer stays =====
print(
    "Will the customer leave? ->",
    "YES" if model.predict(client)[0] == 1 else "NO"
)
