# ===== 1. Import libraries =====
import shutil  # Remove an existing folder
import mlflow.sklearn  # Save the model to a folder
import pandas as pd  # Read and prepare the data
from sklearn.ensemble import RandomForestClassifier

# ===== 2. Read and prepare the data =====
df = pd.read_csv("churn_data.csv")

# get_dummies: Convert the "abonnement" text column into 0/1 columns
X = pd.get_dummies(df.drop(columns=["churn"]), columns=["abonnement"])
y = df["churn"]

# ===== 3. Train the model =====
# random_state=42: Get the same results every time (essential for CI)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# ===== 4. Save the model in the "model" folder =====
# save_model refuses to write into a non-empty folder, so we remove the old one first
# (essential for rerunning the script or for a second Jenkins build)
shutil.rmtree("model", ignore_errors=True)

# No MLflow server is needed here: we save directly to a regular folder,
# exactly as in exporter_modele.py from TP5.
mlflow.sklearn.save_model(model, "model", serialization_format="cloudpickle")

print("Model trained and saved in the model/ folder.")