
# ===== 1. Import the libraries =====
from typing import Literal  # Restrict the possible values of a field

import mlflow  # Load the model from the Model Registry
import mlflow.sklearn
import pandas as pd  # Create the DataFrame expected by the model

from fastapi import FastAPI  # API framework
from pydantic import BaseModel  # Define and validate incoming data


# ===== 2. Create the application =====
app = FastAPI(title="Churn Prediction API")  # Title displayed on the /docs page


# ===== 3. Load the champion model ONCE at startup =====
# (Reloading it for every request would make the API very slow)
mlflow.set_tracking_uri("sqlite:///mlflow.db")

model = mlflow.sklearn.load_model("models:/churn-model@champion")


# ===== 4. Define the expected input data (automatically validated) =====
class Client(BaseModel):
    age: int  # Integer
    salaire: float  # Decimal number
    abonnement: Literal["Basique", "Standard", "Premium"]  # Three possible values
    anciennete: float
    consommation: float


# ===== 5. /health route: Check whether the API is running =====
@app.get("/health")  # GET: retrieve information without sending data
def health():
    return {"status": "ok"}


# ===== 6. /predict route: Receive a customer and return a prediction =====
@app.post("/predict")  # POST: send customer data
def predict(client: Client):  # FastAPI validates the received JSON using Client

    # a) Convert the received customer into a one-row DataFrame
    row = pd.DataFrame([client.model_dump()])

    # b) Convert the "abonnement" text into 0/1 columns, as during training
    row = pd.get_dummies(row)

    # c) Keep the model's expected columns in the correct order;
    # missing columns are filled with 0
    row = row.reindex(columns=model.feature_names_in_, fill_value=0)

    # d) Make a prediction: 1 = customer leaves, 0 = customer stays
    prediction = int(model.predict(row)[0])

    return {
        "churn": prediction,
        "message": "The customer will leave" if prediction == 1
                   else "The customer will stay"
    }
