"""Tests for the FraudScorer class (unit-level, no Flask)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from app.schemas import validate_transaction


VALID_TXN = {
    "transaction_id": "TXN_TEST_001",
    "amount": 1500.0,
    "merchant_category": "electronics",
    "hour_of_day": 14,
    "day_of_week": 2,
    "is_international": 0,
    "device_type": "mobile",
    "payment_method": "card",
    "user_account_age_days": 365,
    "transactions_last_1h": 1,
    "transactions_last_24h": 3,
    "amount_last_24h": 2500.0,
    "distinct_merchants_24h": 2,
    "is_new_device": 0,
    "distance_from_home_km": 5.0,
}

HIGH_RISK_TXN = {**VALID_TXN, "amount": 50000, "is_international": 1,
                  "is_new_device": 1, "hour_of_day": 3, "transactions_last_1h": 5}


def test_valid_transaction_passes_validation():
    errors = validate_transaction(VALID_TXN)
    assert errors == []


def test_missing_field_fails_validation():
    txn = {k: v for k, v in VALID_TXN.items() if k != "amount"}
    errors = validate_transaction(txn)
    assert any("amount" in e for e in errors)


def test_invalid_merchant_category():
    txn    = {**VALID_TXN, "merchant_category": "casino"}
    errors = validate_transaction(txn)
    assert any("merchant_category" in e for e in errors)


def test_invalid_hour():
    txn    = {**VALID_TXN, "hour_of_day": 25}
    errors = validate_transaction(txn)
    assert any("hour_of_day" in e for e in errors)


def test_negative_amount():
    txn    = {**VALID_TXN, "amount": -100.0}
    errors = validate_transaction(txn)
    assert any("amount" in e for e in errors)
