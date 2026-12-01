
import requests  # Send HTTP requests from Python

URL = "http://localhost:8000"  # API address


# ===== 1. Is the API running? =====
print("GET /health ->", requests.get(URL + "/health").json())


# ===== 2. A customer with low consumption and low customer tenure =====
client = {
    "age": 35,
    "salaire": 2500,
    "abonnement": "Standard",
    "anciennete": 1,
    "consommation": 10
}

# json= sends the dictionary as JSON
response = requests.post(URL + "/predict", json=client)

print("POST /predict (customer 1) ->", response.status_code, response.json())


# ===== 3. A loyal customer: high consumption and long customer tenure =====
client2 = {
    "age": 50,
    "salaire": 4000,
    "abonnement": "Premium",
    "anciennete": 10,
    "consommation": 80
}

response = requests.post(URL + "/predict", json=client2)

print("POST /predict (customer 2) ->", response.status_code, response.json())


# ===== 4. An intentional error: age is provided as text =====
# Copy the first customer and replace the age with an invalid value
invalid_customer = dict(client, age="abc")

response = requests.post(URL + "/predict", json=invalid_customer)

print("POST /predict (age='abc') ->", response.status_code)
print("Message:", response.json()["detail"][0]["msg"])
