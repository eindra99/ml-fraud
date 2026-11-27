import pytest
from fastapi.testclient import TestClient

from app.main import app

RISKY = {"amount": 850.0, "hour": 2, "merchant_category": "electronics",
         "distance_from_home_km": 120.0, "is_foreign": 1, "card_present": 0,
         "txn_count_24h": 9, "customer_age": 34, "account_age_days": 45}
SAFE = {"amount": 25.0, "hour": 12, "merchant_category": "grocery",
        "distance_from_home_km": 2.0, "is_foreign": 0, "card_present": 1,
        "txn_count_24h": 2, "customer_age": 50, "account_age_days": 3000}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:      # "with" runs the startup code that loads the model
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_predict_returns_valid_probability(client):
    r = client.post("/predict", json=RISKY)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert set(body) == {"fraud_probability", "is_fraud", "threshold", "model_version"}


def test_risky_scores_higher_than_safe(client):
    risky = client.post("/predict", json=RISKY).json()["fraud_probability"]
    safe = client.post("/predict", json=SAFE).json()["fraud_probability"]
    assert risky > safe


def test_optional_fields_can_be_missing(client):
    payload = {k: v for k, v in SAFE.items() if k not in ("distance_from_home_km", "customer_age")}
    assert client.post("/predict", json=payload).status_code == 200


def test_unknown_category_does_not_crash(client):
    assert client.post("/predict", json={**SAFE, "merchant_category": "crypto"}).status_code == 200


def test_invalid_hour_rejected(client):
    assert client.post("/predict", json={**SAFE, "hour": 25}).status_code == 422


def test_missing_required_field_rejected(client):
    payload = {k: v for k, v in SAFE.items() if k != "amount"}
    assert client.post("/predict", json=payload).status_code == 422
