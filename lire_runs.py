
import mlflow  # Reuse the MLflow module to READ the experiment results

# search_runs returns all runs from the experiment as a pandas DataFrame.
# order_by sorts the rows: "metrics.f1 DESC" = descending F1-score (best first)
runs = mlflow.search_runs(
    experiment_names=["churn-prediction"],
    order_by=["metrics.f1 DESC"]
)

# Columns to display: run name, two parameters, and two metrics
columns = [
    "tags.mlflow.runName",
    "params.n_estimators",
    "params.max_depth",
    "metrics.accuracy",
    "metrics.f1"
]

# Display the results without row numbers
print(runs[columns].to_string(index=False))

# The first row of the sorted DataFrame is the best run
best_run = runs.iloc[0]

print()

# [:8] displays only the first 8 characters of the run ID
print(
    "Best run:", best_run["tags.mlflow.runName"],
    "| ID:", best_run["run_id"][:8],
    "..."
)
