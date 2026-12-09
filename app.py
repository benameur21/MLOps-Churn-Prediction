
# ===== 1. Import libraries =====
import os  # Read environment variables
from typing import Literal  # Restrict the possible values of a field
import mlflow  # Load the model (Registry or folder)
import mlflow.sklearn
import pandas as pd  # Create the DataFrame expected by the model
from fastapi import FastAPI  # API framework
from pydantic import BaseModel  # Describe and validate incoming data

# ===== 2. Create the application =====
app = FastAPI(title="Churn Prediction API")  # The title appears on the /docs page

# ===== 3. Read configuration from environment variables =====
# Nothing is hardcoded: the same code works locally, in a standalone
# container, or in Docker Compose. Only the variables change.
# os.getenv("NAME", "value"): returns the variable value or the default value
# if the variable does not exist.
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_URI = os.getenv("MODEL_URI", "models:/churn-model@champion")

# ===== 4. Load the champion model ONCE at startup =====
# MODEL_URI can be a Registry URI (models:/...) or a regular folder (model)
mlflow.set_tracking_uri(TRACKING_URI)
model = mlflow.sklearn.load_model(MODEL_URI)
print(f"Model loaded from: {MODEL_URI}")

# ===== 5. Define the expected data (automatically validated) =====
class Client(BaseModel):
    age: int  # Integer
    salaire: float  # Decimal number
    abonnement: Literal["Basique", "Standard", "Premium"]  # 3 possible values
    anciennete: float
    consommation: float

# ===== 6. /health route: check whether the API is running =====
@app.get("/health")
def health():
    return {"status": "ko"}

# ===== 7. /predict route: receive a customer and return a prediction =====
@app.post("/predict")
def predict(client: Client):
    # a) Convert the received customer data into a one-row DataFrame
    row = pd.DataFrame([client.model_dump()])

    # b) Convert the "abonnement" text into 0/1 columns, as during training
    row = pd.get_dummies(row)

    # c) Keep the model's columns in the correct order; missing columns get 0
    row = row.reindex(columns=model.feature_names_in_, fill_value=0)

    # d) Make a prediction: 1 = leaves, 0 = stays
    result = int(model.predict(row)[0])

    return {
        "churn": result,
        "message": "The customer will leave" if result == 1 else "The customer will stay"
    }
