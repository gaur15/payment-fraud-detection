"""Integration tests for Flask API endpoints (no live model needed)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import json


VALID_TXN = {
    "transaction_id": "TXN_API_TEST",
    "amount": 500.0,
    "merchant_category": "grocery",
    "hour_of_day": 10,
    "day_of_week": 1,
    "is_international": 0,
    "device_type": "mobile",
    "payment_method": "card",
    "user_account_age_days": 500,
    "transactions_last_1h": 0,
    "transactions_last_24h": 2,
    "amount_last_24h": 1000.0,
    "distinct_merchants_24h": 1,
    "is_new_device": 0,
    "distance_from_home_km": 3.0,
}


@pytest.fixture
def client():
    from app.flask_app import app
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code in [200, 503]
    data = json.loads(response.data)
    assert "status" in data
    assert "model_loaded" in data


def test_stats_endpoint(client):
    response = client.get("/stats")
    assert response.status_code == 200
    data = json.loads(response.data)
    assert "total_scored" in data


def test_predict_missing_body(client):
    response = client.post("/predict", content_type="application/json", data="not json")
    assert response.status_code == 400


def test_predict_invalid_merchant(client):
    txn = {**VALID_TXN, "merchant_category": "casino"}
    response = client.post("/predict", json=txn)
    assert response.status_code == 422


def test_predict_missing_field(client):
    txn = {k: v for k, v in VALID_TXN.items() if k != "amount"}
    response = client.post("/predict", json=txn)
    assert response.status_code == 422


def test_batch_missing_transactions_key(client):
    response = client.post("/predict/batch", json={"data": []})
    assert response.status_code == 400


def test_batch_empty_list(client):
    response = client.post("/predict/batch", json={"transactions": []})
    assert response.status_code == 400


def test_404_returns_json(client):
    response = client.get("/nonexistent")
    assert response.status_code == 404
    data = json.loads(response.data)
    assert "error" in data
