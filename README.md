# Fraud Detection System

A machine learning service that scores bank transactions for fraud risk. A scikit-learn model does the scoring, a FastAPI service exposes it over HTTP, and every prediction is stored in MySQL together with the model version that made it. The whole system can be started with Docker Compose.

## Architecture

```
Client --> FastAPI (validate input) --> Model (loaded once) --> decision
                  |
                  +--> MySQL: predictions + model_versions

Offline, one time:  train.py -> compare models -> choose threshold -> save model + metadata
```

## Dataset

Kaggle "Credit Card Fraud Detection" (ULB Machine Learning Group): 284,807 transactions, 492 of them fraud (0.17%).
Columns: Time, Amount, V1 to V28 (anonymised with PCA) and Class (1 = fraud).

The data is heavily imbalanced, so accuracy is not used. A model that always predicts "genuine" scores 99.83% accuracy and catches no fraud. Models are judged with precision, recall, F1 and PR-AUC.

## Method

- Stratified 60/20/20 split into train, validation and test sets, so each part keeps the same fraud rate.
- Preprocessing and model live in one scikit-learn Pipeline, so the scaler is fitted on training data only (no leakage).
- Two models compared on validation PR-AUC: logistic regression (baseline) and a random forest.
- The decision threshold is chosen on the validation set (best F1), not left at 0.5.
- The test set is used once, at the end, with the threshold already fixed.

## Results

| Model | Validation PR-AUC |
|---|---|
| Logistic regression (baseline) | 0.6857 |
| Random forest (selected) | 0.7818 |

Chosen threshold: 0.6686 (selected on validation data).

Final test results (used once):

| Precision | Recall | F1 | PR-AUC |
|---|---|---|---|
| 0.9059 | 0.7778 | 0.8370 | 0.8594 |

Test confusion matrix: 77 frauds caught, 22 missed, 8 genuine transactions wrongly flagged, 56,855 correctly allowed.

The test set has only 99 frauds, so these numbers are somewhat noisy.

## Setup

Developed and tested on Python 3.15.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Download `creditcard.csv` from Kaggle and place it in `data/`.

## Train

```bash
python -m src.train
```

This creates `models/model.joblib` and `models/metadata.json`.

## Run the API (needs MySQL)

Create an empty database named `fraud_db`, then give the app its address through an environment variable. Never put the password in the code. If the password contains special characters such as `#` or `@`, they must be URL-encoded.

```bash
export DATABASE_URL="mysql+pymysql://root:YOUR_PASSWORD@localhost:3306/fraud_db"
uvicorn src.main:app --reload
```

Interactive docs are at http://127.0.0.1:8000/docs. Tables are created automatically on startup.
To fill the database with sample transactions from the test split: `python -m src.send_samples`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | /predict | Score one transaction and store the result |
| GET | /predictions/{id} | Fetch one stored prediction (404 if missing) |
| GET | /predictions | List predictions (limit, offset, flagged_only) |
| GET | /stats | Totals, flagged rate, average score, counts per model version |
| GET | /health | Liveness check and loaded model version |

Invalid input (missing field, wrong type, negative amount) returns 422 before it reaches the model. If the database is unavailable, /predict returns 503.

## Tests

```bash
python -m pytest
```

18 tests: data split, metric logic and the API. The API tests use a small throwaway model and an in-memory SQLite database, so they need neither the Kaggle file nor MySQL.

## Docker

The API and a MySQL database can be started together with Docker Compose.

```bash
python -m src.train                      # models/ must exist before building
pip freeze > requirements-docker.txt     # pin the exact library versions the model was trained with
docker compose up --build                # API on :8000, MySQL on :3307
```

- Two containers: `db` (MySQL 8) and `api`. The API waits until the database passes its health check, then creates its tables on startup.
- The container has its own fresh database, separate from any MySQL on the host.
- Open http://localhost:8000/docs, and `python -m src.send_samples` sends sample transactions to the container.
- Stop it with `docker compose down`.
- The password in `docker-compose.yml` is a demo value for local use only.

## Project structure

```
src/
  data_prep.py       load and split the data
  explore.py         look at the data
  evaluate.py        metrics and threshold selection
  train_baseline.py  logistic regression baseline
  train.py           compare models, choose threshold, save the best
  model_loader.py    load the model once, score one transaction
  schemas.py         request and response shapes (Pydantic)
  db.py              tables and connection (SQLAlchemy, MySQL)
  main.py            FastAPI app and endpoints
  send_samples.py    send test-set transactions to a running API
  drift_check.py     compare the recent flagged rate with the training rate
tests/               data, metric and API tests
sql/                 EXPLAIN queries used to check the indexes
Dockerfile, docker-compose.yml, .dockerignore, requirements-docker.txt
```

## Design decisions

- Threshold chosen on validation, never on test.
- Model loaded once at startup, not per request.
- Every prediction stores its model version, so any decision can be traced to the model that made it.
- Indexes on `created_at` and `is_fraud` for time-range and flagged-only queries.
- If the database fails, the request is rolled back and returns 503, so no decision goes unrecorded.
- Library versions are pinned for the Docker image, because a saved model should be loaded with the same scikit-learn version it was trained with.

## Limitations

- The V1 to V28 features are anonymised, so they cannot be explained in business terms.
- The dataset is an older public sample, not live data, so real-world performance would differ.
- No authentication on the API.
- The drift check is a simple rule of thumb (it warns when the flagged rate moves more than 3x), not a full monitoring system.
- The tests use SQLite, while the app is run against MySQL.
- The Docker setup uses a demo password and is meant for local use, not production.

## Possible next steps

API key authentication and rate limiting, cross-validation, gradient boosting, explanations for flagged transactions, continuous integration, and database migrations.