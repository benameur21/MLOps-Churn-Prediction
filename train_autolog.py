
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


# ===== 1. Load and prepare the dataset =====
df = pd.read_csv("churn_data.csv")

X = pd.get_dummies(
    df[["age", "salaire", "abonnement", "anciennete", "consommation"]],
    drop_first=True
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    df["churn"],
    test_size=0.2,
    random_state=42
)


# ===== 2. Configure the MLflow experiment =====
mlflow.set_experiment("churn-prediction")


# Enable automatic logging for scikit-learn:
# MLflow automatically logs the model parameters, metrics, and the model itself.
mlflow.sklearn.autolog(serialization_format="cloudpickle")


# ===== 3. Train the model and automatically log the experiment =====
with mlflow.start_run(run_name="auto-experiment"):

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=4,
        random_state=42
    )

    model.fit(X_train, y_train)  # Automatic logging is triggered by fit()

    # score() calculates the accuracy on the test data
    print("Accuracy:", model.score(X_test, y_test))
