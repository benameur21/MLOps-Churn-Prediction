# ===== 1. Prepare the environment BEFORE importing the application =====
import os

# app.py reads MODEL_URI when imported: we point it to the "model" folder
os.environ["MODEL_URI"] = "model"

from fastapi.testclient import TestClient  # Fake HTTP client, without a server or port
from app import app

client = TestClient(app)

# A typical client, reused by several tests
CLIENT = {
    "age": 35,
    "salaire": 2500,
    "abonnement": "Standard",
    "anciennete": 1,
    "consommation": 10
}

# ===== 2. Tests: pytest executes every function whose name starts with test_ =====

# assert: if the condition is false, the test fails and the pipeline turns red

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_at_risk_customer_leaves():
    # Low consumption and short customer history: the model should predict churn
    response = client.post("/predict", json=CLIENT)
    assert response.status_code == 200
    assert response.json()["churn"] == 1


def test_loyal_customer_stays():
    loyal = dict(
        CLIENT,
        age=50,
        salaire=4000,
        abonnement="Premium",
        anciennete=10,
        consommation=80
    )
    response = client.post("/predict", json=loyal)
    assert response.status_code == 200
    assert response.json()["churn"] == 0


def test_invalid_data_is_rejected():
    invalid = dict(CLIENT, age="abc")
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422  # 422: invalid data