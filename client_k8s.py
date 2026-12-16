# ===== client_k8s.py: Send requests to the API and display the responses =====

import sys  # Read the address provided in the command
import requests  # Send HTTP requests

# 1. API address: first command-line argument (e.g. http://127.0.0.1:53712)
url = sys.argv[1]

# 2. A fictional customer with the same fields as in app.py
customer = {
    "age": 35,
    "salaire": 2500,
    "abonnement": "Standard",
    "anciennete": 1,
    "consommation": 10
}

# 3. Send 20 requests. Each requests.post opens a new connection:
# The Service can therefore select a different Pod for each request.
for i in range(20):
    r = requests.post(url + "/predict", json=customer)
    print(i + 1, r.status_code, r.json())