# MLOps — Customer Churn Prediction

<p align="center">
  <strong>An End-to-End MLOps Pipeline for Customer Churn Prediction</strong>
  <br/>
  Building, tracking, testing, containerizing, and automating the deployment of a Machine Learning model.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" />
  <img src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi" />
  <img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?logo=mlflow" />
  <img src="https://img.shields.io/badge/Docker-Containerization-2496ED?logo=docker" />
  <img src="https://img.shields.io/badge/Jenkins-CI%2FCD-D24939?logo=jenkins" />
  <img src="https://img.shields.io/badge/GitHub%20Actions-Automation-2088FF?logo=githubactions" />
</p>

---

## Overview

This project implements an end-to-end **Machine Learning Operations (MLOps)** workflow for predicting customer churn.

The objective is to build a complete and reproducible Machine Learning lifecycle, going beyond model training to include experiment tracking, model registration, model version management, API development, automated testing, Docker containerization, and CI/CD automation.

A Random Forest classifier is used to predict whether a customer is likely to leave a service.

The project explores two CI/CD approaches:

- **GitHub Actions:** Automated training, testing, Docker image building, and publishing.
- **Jenkins:** A second CI/CD pipeline for training, testing, containerization, and publishing images to GitHub Container Registry.

## Project Objectives

- Develop a Machine Learning model for customer churn prediction.
- Generate and prepare customer churn data.
- Track experiments using MLflow.
- Register and manage trained models.
- Use model aliases to identify the champion model.
- Develop a REST API using FastAPI.
- Validate API behavior through automated tests.
- Package the application using Docker.
- Automate the workflow using GitHub Actions.
- Implement a Jenkins CI/CD pipeline.
- Publish Docker images to GitHub Container Registry (GHCR).

## Architecture

The project follows this end-to-end workflow:

```text
              Customer Churn Dataset
                        |
                        v
                Data Preparation
                        |
                        v
               Random Forest Model
                        |
                        v
                 MLflow Tracking
                        |
                        v
              Model Registration
                        |
                        v
               Champion Model
                        |
                        v
                  FastAPI
                        |
                        v
               Automated Tests
                        |
                        v
                Docker Image
                        |
                +-------+-------+
                |               |
                v               v
          GitHub Actions      Jenkins
                |               |
                +-------+-------+
                        |
                        v
               GitHub Container
                   Registry
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas |
| Experiment Tracking | MLflow |
| API Development | FastAPI, Pydantic |
| Automated Testing | Pytest |
| Containerization | Docker, Docker Compose |
| CI/CD | GitHub Actions, Jenkins |
| Container Registry | GitHub Container Registry (GHCR) |
| Version Control | Git, GitHub |

---

## 1. Machine Learning Model

### Dataset

The project uses a synthetic customer churn dataset containing **500 customer records**.

The dataset is generated using Python and contains the following features:

| Feature | Description |
|---|---|
| `age` | Customer age |
| `salaire` | Customer salary |
| `abonnement` | Subscription type |
| `anciennete` | Customer tenure |
| `consommation` | Customer consumption |
| `churn` | Target variable |

The target variable has two possible outcomes:

- `0` — Customer stays.
- `1` — Customer leaves.

### Class Distribution

| Class | Number of Customers |
|---|---:|
| Customers who stay (`0`) | 481 |
| Customers who leave (`1`) | 19 |
| **Total** | **500** |

The dataset represents an imbalanced classification problem. Therefore, metrics such as Recall and F1-score are particularly relevant when evaluating the model's ability to identify customers likely to churn.

### Model: Random Forest

The selected algorithm is a Random Forest Classifier.

Main configuration:

```python
RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
```

The fixed random state supports reproducibility of the training process.

---

## 2. Experiment Tracking & Model Management

**MLflow** is used to track experiments, register trained models, and manage model versions.

The workflow includes:

- Logging training experiments.
- Recording evaluation metrics.
- Comparing experiment runs.
- Registering the trained model.
- Managing model versions.
- Assigning the `champion` alias to the selected model.
- Loading the champion model for inference.

### MLflow Configuration

Tracking URI:

```python
mlflow.set_tracking_uri("sqlite:///mlflow.db")
```

Experiment name:

```text
churn-prediction
```

Registered model:

```text
churn-model
```

Model alias:

```text
champion
```

The registered model can be loaded using:

```python
mlflow.sklearn.load_model(
    "models:/churn-model@champion"
)
```

The project also supports exporting the trained model into a local `model/` directory for standalone API execution and CI/CD workflows.

---

## 3. REST API — FastAPI

**FastAPI** exposes the trained Machine Learning model through HTTP endpoints.

It allows clients to submit customer information and receive churn predictions.

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API availability |
| POST | `/predict` | Predict customer churn |
| GET | `/docs` | Interactive API documentation |

### Example Prediction Request

```json
{
  "age": 35,
  "salaire": 2500,
  "abonnement": "Standard",
  "anciennete": 1,
  "consommation": 10
}
```

### Example Response

```json
{
  "churn": 1,
  "message": "The customer will leave"
}
```

The API validates incoming data using Pydantic and prepares the input features according to the model's expected format.

---

## 4. Automated Testing

**Pytest** is used to validate the application before deployment.

The project contains two test files:

| File | Purpose |
|---|---|
| `test_api.py` | Tests API functionality |
| `test_ci.py` | Tests the CI training and prediction workflow |

The tests cover:

- API health verification.
- Prediction for a customer likely to churn.
- Prediction for a loyal customer.
- Invalid input validation.
- Expected HTTP response codes.
- Model prediction behavior.

Example:

```python
def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
```

Automated tests are integrated into the CI/CD workflows to help detect problems before the application image is published.

---

## 5. Docker Containerization

Docker packages the FastAPI application, dependencies, and required model files into a portable container image.

The project includes two Docker configurations:

- Root `Dockerfile`: Builds the customer churn API image.
- `jenkins/Dockerfile`: Builds the Jenkins environment.

The root `docker-compose.yml` and `jenkins/docker-compose.yml` provide separate Compose configurations for their respective environments.

### Build the API Image

```bash
docker build -t churn-api:latest .
```

### Run the API Container

```bash
docker run -p 8000:8000 churn-api:latest
```

The application container must have access to the exported model files required for inference.

---

## 6. Continuous Integration & Delivery

The project implements two CI/CD pipelines to automate the Machine Learning application lifecycle.

### 6.1 GitHub Actions

GitHub Actions automates model training, testing, Docker image creation, and publishing.

The workflow is defined in:

```text
.github/workflows/ci.yml
```

The pipeline performs the following steps:

1. Check out the repository.
2. Set up Python 3.11.
3. Install project dependencies.
4. Train the Machine Learning model.
5. Run automated tests.
6. Upload the exported model as a workflow artifact.
7. Download the model in the image-building job.
8. Build the Docker image.
9. Publish the image to GHCR when changes are pushed to `develop`.

**Workflow triggers:**

- Pushes to `develop`.
- Pushes to branches matching `tp*`.
- Pull requests targeting `develop`.

The workflow uses GitHub Actions artifacts to transfer the exported model between jobs.

### 6.2 Jenkins CI/CD

Jenkins provides a second CI/CD pipeline defined in:

```text
jenkins/Jenkinsfile
```

The pipeline automates the following stages:

| Stage | Responsibility |
|---|---|
| Install | Create a Python virtual environment and install dependencies |
| Train | Train and export the churn prediction model |
| Tests | Run automated tests and generate a JUnit report |
| Docker Image | Build the Docker image |
| Publish to GHCR | Authenticate and push the image to GitHub Container Registry |

The publishing stage runs only on the `develop` branch.

Jenkins credentials are managed through the Jenkins Credentials Store rather than being hardcoded in the pipeline.

The GitHub credential is referenced through the following ID:

```text
github-pat
```

### Jenkins Environment

The Jenkins environment is configured using Docker Compose.

Start Jenkins from the repository root:

```bash
docker compose -f jenkins/docker-compose.yml up --build -d
```

Access the Jenkins dashboard:

`http://localhost:8080`

For a Multibranch Pipeline, configure the Script Path as:

```text
jenkins/Jenkinsfile
```

---

## 7. GitHub Container Registry (GHCR)

The project uses **GitHub Container Registry** to store and distribute Docker images.

Image naming convention:

```text
ghcr.io/<github-username>/churn-api:<tag>
```

The two pipelines use different tagging strategies:

| Pipeline | Image Tags |
|---|---|
| GitHub Actions | `latest` and Git commit SHA |
| Jenkins | `jenkins-<BUILD_NUMBER>` |

This makes it easier to identify the pipeline build associated with each published image.

---

## 8. Project Structure

The repository is organized as follows:

```text
TP1/
│
├── .dockerignore
├── .gitignore
│
├── app.py
├── charger_modele.py
├── churn_data.csv
├── churn_model.ipynb
├── deplacer_alias.py
├── docker-compose.yml
├── Dockerfile
├── enregistrer_modele.py
├── entrainer_ci.py
├── exporter_modele.py
├── generate_data.py
├── lire_runs.py
├── load_champion.py
├── mlflow.db
├── model.pkl
├── M+ REFLEXION.md
├── register_model.py
├── requirements-dev.txt
├── requirements.txt
├── test_api.py
├── test_ci.py
│
├── jenkins/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── Jenkinsfile
│
├── model/
│   └── MLflow exported model files
│
└── .github/
    └── workflows/
        └── ci.yml
```

### Main Scripts & Responsibilities

| File | Responsibility |
|---|---|
| `generate_data.py` | Generates the synthetic customer churn dataset |
| `churn_model.ipynb` | Notebook for Machine Learning experimentation |
| `entrainer_ci.py` | Trains and exports the model for the CI workflow |
| `app.py` | Implements the FastAPI application |
| `charger_modele.py` | Handles model loading |
| `exporter_modele.py` | Exports the trained MLflow model |
| `enregistrer_modele.py` | Handles model registration |
| `register_model.py` | Provides model registration functionality |
| `deplacer_alias.py` | Manages the model alias |
| `load_champion.py` | Loads the registered champion model |
| `lire_runs.py` | Reads and inspects MLflow experiment runs |
| `test_api.py` | Tests API endpoints and behavior |
| `test_ci.py` | Tests the CI training and prediction workflow |
| `Dockerfile` | Builds the API Docker image |
| `docker-compose.yml` | Defines the root Docker Compose environment |
| `jenkins/Dockerfile` | Builds the Jenkins environment |
| `jenkins/docker-compose.yml` | Configures the Jenkins container |
| `jenkins/Jenkinsfile` | Defines the Jenkins CI/CD pipeline |
| `.github/workflows/ci.yml` | Defines the GitHub Actions workflow |

*Note: `mlflow.db`, `model.pkl`, and the `model/` directory are local or generated artifacts. Their inclusion in Git depends on the project's `.gitignore` and workflow requirements.*

---

## 9. Getting Started

### Prerequisites

Make sure the following tools are installed:

- Python 3.11
- Git
- Docker Desktop
- Jenkins (for the Jenkins pipeline)
- A GitHub account

### Step 1. Clone the Repository

```bash
git clone https://github.com/benameur21/MLOps-Churn-Prediction.git

cd MLOps-Churn-Prediction
```

### Step 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3. Install Dependencies

```bash
pip install -r requirements.txt -r requirements-dev.txt
```

### Step 4. Generate the Dataset (Optional)

If you want to regenerate the synthetic dataset:

```bash
python generate_data.py
```

### Step 5. Train and Export the Model

```bash
python entrainer_ci.py
```

The exported model is saved in the local `model/` directory.

### Step 6. Run Automated Tests

```bash
pytest test_api.py test_ci.py -v
```

### Step 7. Start the API

For standalone inference using the exported model, configure the model URI in Windows PowerShell:

```powershell
$env:MODEL_URI = "model"
```

Start the API:

```bash
uvicorn app:app --reload --port 8000
```

Open the interactive API documentation:

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Step 8. Build the Docker Image

```bash
docker build -t churn-api:latest .
```

### Step 9. Run the Docker Container

```bash
docker run -p 8000:8000 churn-api:latest
```

*The Docker image must contain or otherwise have access to the model files required by the API.*

---

## 10. Learning Outcomes

Through this project, the following MLOps concepts are explored:

- Synthetic data generation and preparation.
- Machine Learning model training.
- Experiment tracking with MLflow.
- Model registration and version management.
- Champion model alias management.
- Model serialization and export.
- REST API development with FastAPI.
- Automated testing with Pytest.
- Docker-based application packaging.
- Docker Compose environment configuration.
- CI/CD automation with GitHub Actions.
- Jenkins pipeline configuration.
- Secure credential management.
- Automated Docker image publishing to GHCR.

## 11. Future Improvements

Potential extensions include:

- Model monitoring and prediction logging.
- Data validation and drift detection.
- Automated model retraining.
- API performance and load testing.
- Kubernetes-based deployment.
- Improved handling of imbalanced datasets.
- Model performance monitoring in production.

---

## Author

**Islem Ben Ameur**

Data Science & Artificial Intelligence Engineering Student  

---

<p align="center">
  <strong>From Machine Learning experimentation to automated deployment.</strong>
  <br/>
  <em>Building reproducible, testable, and deployable ML systems.</em>
</p>
