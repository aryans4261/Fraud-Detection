"""Phase 5: API tests. Run from the project root:  python -m pytest
These tests train a tiny throwaway model and use an in-memory SQLite database,
so they need neither the Kaggle dataset nor MySQL.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from src.main import create_app

COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def make_payload(**overrides):
    payload = {c: 0.0 for c in COLUMNS}
    payload["Amount"] = 25.0
    payload.update(overrides)
    return payload


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("models")
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 30)), columns=COLUMNS)
    y = (X["V1"] + rng.normal(scale=0.4, size=600) > 1.0).astype(int)
    joblib.dump(LogisticRegression(max_iter=1000).fit(X, y), model_dir / "model.joblib")
    metadata = {
        "model_version": "test-v1", "model_name": "logistic_regression",
        "trained_at": "2026-01-01T00:00:00+00:00", "threshold": 0.5,
        "feature_columns": COLUMNS, "reference_flagged_rate": 0.1,
        "validation_metrics": {"precision": 0.9, "recall": 0.8, "f1": 0.85, "pr_auc": 0.9},
        "test_metrics": {},
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata))

    app = create_app(model_dir=model_dir, database_url="sqlite://")
    with TestClient(app) as test_client:       # "with" runs startup, so the model loads
        yield test_client


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": "test-v1"}


def test_predict_returns_expected_fields(client):
    r = client.post("/predict", json=make_payload())
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"id", "fraud_probability", "is_fraud", "threshold", "model_version"}
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert isinstance(body["is_fraud"], bool)
    assert isinstance(body["id"], int)
    assert body["model_version"] == "test-v1"


def test_high_signal_transaction_scores_higher(client):
    low = client.post("/predict", json=make_payload(V1=-3.0)).json()
    high = client.post("/predict", json=make_payload(V1=3.0)).json()
    assert high["fraud_probability"] > low["fraud_probability"]


def test_missing_field_is_rejected(client):
    payload = make_payload()
    del payload["V5"]
    assert client.post("/predict", json=payload).status_code == 422


def test_wrong_type_is_rejected(client):
    assert client.post("/predict", json=make_payload(V3="abc")).status_code == 422


def test_negative_amount_is_rejected(client):
    assert client.post("/predict", json=make_payload(Amount=-5)).status_code == 422


def test_stored_prediction_matches_response(client):
    created = client.post("/predict", json=make_payload(Amount=77.5)).json()
    stored = client.get(f"/predictions/{created['id']}").json()
    assert stored["id"] == created["id"]
    assert stored["amount"] == 77.5
    assert stored["fraud_probability"] == pytest.approx(created["fraud_probability"])
    assert stored["model_version"] == "test-v1"


def test_unknown_prediction_returns_404(client):
    assert client.get("/predictions/999999").status_code == 404


def test_list_respects_limit_and_flagged_filter(client):
    for _ in range(3):
        client.post("/predict", json=make_payload(V1=4.0))
    assert len(client.get("/predictions?limit=2").json()) == 2
    flagged = client.get("/predictions?flagged_only=true&limit=500").json()
    assert len(flagged) >= 3
    assert all(item["is_fraud"] for item in flagged)


def test_invalid_limit_is_rejected(client):
    assert client.get("/predictions?limit=0").status_code == 422


def test_stats_are_consistent(client):
    s = client.get("/stats").json()
    assert s["total_predictions"] >= 1
    assert 0.0 <= s["flagged_rate"] <= 1.0
    assert s["flagged"] <= s["total_predictions"]
    assert s["by_model_version"]["test-v1"] == s["total_predictions"]
