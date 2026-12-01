
# train_mlflow.py
# Version 2: Three Experiments

# ===== 1. Import the libraries =====
import pandas as pd  # Read and manipulate the CSV file
import mlflow  # Main MLflow module
import mlflow.sklearn  # MLflow integration for scikit-learn

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Four metrics to evaluate model performance
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# ===== 2. Load the dataset (only once) =====
df = pd.read_csv("churn_data.csv")  # Dataset containing 500 customers
y = df["churn"]  # Target: 1 = customer leaves, 0 = customer stays


# ===== 3. Function: Prepare the data using a list of columns =====
def prepare_data(columns):
    # Convert categorical values into numerical columns (if necessary)
    X = pd.get_dummies(df[columns], drop_first=True)

    # 80% training / 20% testing, using the same split each time
    return train_test_split(X, y, test_size=0.2, random_state=42)


# ===== 4. Function: Run ONE experiment and log it in MLflow =====
def run_experiment(name, n_estimators, max_depth, columns):

    X_train, X_test, y_train, y_test = prepare_data(columns)

    # Start an MLflow run with the experiment name
    with mlflow.start_run(run_name=name):

        model = RandomForestClassifier(
            n_estimators=n_estimators,  # Number of trees
            max_depth=max_depth,        # Maximum tree depth
            random_state=42             # Ensure reproducible results
        )

        model.fit(X_train, y_train)  # Train the model
        predictions = model.predict(X_test)  # Predict the 100 test customers

        # --- Parameters: Experiment configuration ---
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("features", ",".join(columns))  # Features used

        # --- Metrics: Experiment results ---
        mlflow.log_metric("accuracy", accuracy_score(y_test, predictions))

        # zero_division=0 avoids errors if the model predicts no positive cases
        mlflow.log_metric(
            "precision",
            precision_score(y_test, predictions, zero_division=0)
        )

        mlflow.log_metric(
            "recall",
            recall_score(y_test, predictions, zero_division=0)
        )

        mlflow.log_metric(
            "f1",
            f1_score(y_test, predictions, zero_division=0)
        )

        # --- Artifact: Save the trained model in this run ---
        mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format="cloudpickle"
        )

        print(
            name,
            "-> Accuracy:", round(accuracy_score(y_test, predictions), 3),
            "| F1-score:", round(f1_score(y_test, predictions, zero_division=0), 3)
        )


# ===== 5. Main program =====
mlflow.set_experiment("churn-prediction")  # Use the same experiment as Step 1

ALL_FEATURES = [
    "age",
    "salaire",
    "abonnement",
    "anciennete",
    "consommation"
]

# Experiment 1: 100 trees, maximum depth 5, all features
run_experiment("experiment-1", 100, 5, ALL_FEATURES)

# Experiment 2: Simpler model (50 trees, maximum depth 3)
run_experiment("experiment-2", 50, 3, ALL_FEATURES)

# Experiment 3: Remove the salary feature
run_experiment(
    "experiment-3",
    100,
    5,
    ["age", "abonnement", "anciennete", "consommation"]
)
