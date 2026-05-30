"""Tests for data loading, cleaning, and encoding."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
import pandas as pd
from src.data_preprocessing import (
    clean_data, encode_categoricals, split_and_scale, validate_schema,
    CATEGORICAL_COLS, NUMERIC_COLS, TARGET,
)
from src.feature_engineering import engineer_features


@pytest.fixture
def sample_df():
    n = 500
    np.random.seed(42)
    return pd.DataFrame({
        "transaction_id":         [f"TXN_{i:06d}" for i in range(n)],
        "user_id":                np.random.randint(1, 100, n),
        "timestamp":              pd.date_range("2024-01-01", periods=n, freq="1h"),
        "hour_of_day":            np.random.randint(0, 24, n),
        "day_of_week":            np.random.randint(0, 7, n),
        "month":                  np.random.randint(1, 13, n),
        "amount":                 np.random.lognormal(4.5, 1.5, n),
        "merchant_category":      np.random.choice(["grocery","electronics","travel"], n),
        "device_type":            np.random.choice(["mobile","desktop"], n),
        "payment_method":         np.random.choice(["card","upi"], n),
        "is_international":       np.random.randint(0, 2, n),
        "user_account_age_days":  np.random.randint(1, 2000, n),
        "transactions_last_1h":   np.random.randint(0, 5, n),
        "transactions_last_24h":  np.random.randint(0, 20, n),
        "amount_last_24h":        np.random.lognormal(6.0, 1.5, n),
        "distinct_merchants_24h": np.random.randint(1, 8, n),
        "is_new_device":          np.random.randint(0, 2, n),
        "distance_from_home_km":  np.abs(np.random.lognormal(2.0, 2.0, n)),
        "is_fraud":               np.random.choice([0,1], n, p=[0.99, 0.01]),
    })


def test_validate_schema_passes(sample_df):
    validate_schema(sample_df)


def test_validate_schema_missing_col(sample_df):
    with pytest.raises(ValueError):
        validate_schema(sample_df.drop(columns=["is_fraud"]))


def test_clean_removes_duplicates(sample_df):
    duped   = pd.concat([sample_df, sample_df.iloc[:10]], ignore_index=True)
    cleaned = clean_data(duped)
    assert len(cleaned) == len(sample_df)


def test_clean_fills_nulls(sample_df):
    df = sample_df.copy()
    df.loc[:5, "amount"] = np.nan
    cleaned = clean_data(df)
    assert cleaned["amount"].isnull().sum() == 0


def test_encode_removes_cat_cols(sample_df):
    cleaned = clean_data(sample_df)
    encoded = encode_categoricals(cleaned)
    for col in CATEGORICAL_COLS:
        assert col not in encoded.columns


def test_encode_adds_dummies(sample_df):
    cleaned = clean_data(sample_df)
    encoded = encode_categoricals(cleaned)
    assert any(c.startswith("merchant_category_") for c in encoded.columns)


def test_split_covers_all_rows(sample_df):
    cleaned  = clean_data(sample_df)
    encoded  = encode_categoricals(cleaned)
    data     = split_and_scale(encoded)
    total    = len(data["X_train"]) + len(data["X_val"]) + len(data["X_test"])
    assert total == len(cleaned)


def test_feature_engineering_adds_velocity(sample_df):
    result = engineer_features(sample_df)
    assert "velocity_ratio" in result.columns
    assert "is_velocity_burst" in result.columns


def test_feature_engineering_adds_temporal(sample_df):
    result = engineer_features(sample_df)
    for col in ["hour_sin","hour_cos","is_late_night","is_weekend"]:
        assert col in result.columns


def test_feature_engineering_no_row_loss(sample_df):
    result = engineer_features(sample_df)
    assert len(result) == len(sample_df)
