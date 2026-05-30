"""
feature_engineering.py
-----------------------
Creates fraud-specific features on top of raw cleaned data.

Key feature families:
  1. Temporal features    — sin/cos hour encoding, late night flag, weekend
  2. Velocity features    — txn rate per hour, amount rate, merchant diversity
  3. Behavioral features  — deviation from user's usual amount
  4. Risk score features  — composite fraud risk signal
  5. Device/location      — new device + international + distance combo flags
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


# ── 1. Temporal Features ───────────────────────────────────────────────────────
def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cyclical encoding of hour (sin/cos) so that hour 23 and hour 0
    are numerically close — which they are in reality but not if left raw.
    """
    df = df.copy()
    df["hour_sin"]    = np.sin(2 * np.pi * df["hour_of_day"] / 24)
    df["hour_cos"]    = np.cos(2 * np.pi * df["hour_of_day"] / 24)
    df["day_sin"]     = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_cos"]     = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["is_late_night"] = ((df["hour_of_day"] >= 0) & (df["hour_of_day"] <= 5)).astype(int)
    df["is_weekend"]    = (df["day_of_week"] >= 5).astype(int)
    df["is_business_hours"] = ((df["hour_of_day"] >= 9) & (df["hour_of_day"] <= 18)).astype(int)
    logger.info("Temporal features added")
    return df


# ── 2. Velocity Features ───────────────────────────────────────────────────────
def add_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Velocity = how fast is this user transacting?
    Card testers often do rapid small transactions before a big fraud.
    """
    df = df.copy()
    # Transactions per hour rate
    df["velocity_ratio"]         = df["transactions_last_1h"] / (df["transactions_last_24h"] + 1)
    # Amount concentration in last hour
    df["amount_velocity"]        = df["amount"] / (df["amount_last_24h"] + 1)
    # Merchant diversity — many different merchants in 24h is suspicious
    df["merchant_diversity_rate"] = df["distinct_merchants_24h"] / (df["transactions_last_24h"] + 1)
    # Burst flag — 3+ txns in last hour
    df["is_velocity_burst"]      = (df["transactions_last_1h"] >= 3).astype(int)
    logger.info("Velocity features added")
    return df


# ── 3. Behavioural Features ────────────────────────────────────────────────────
def add_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    How different is this transaction from the user's recent normal?
    High deviation from typical spending = fraud signal.
    """
    df = df.copy()
    avg_txn_amount = df["amount_last_24h"] / (df["transactions_last_24h"] + 1)
    df["amount_deviation"] = (df["amount"] - avg_txn_amount) / (avg_txn_amount + 1)
    df["is_high_amount"]   = (df["amount"] > df["amount"].quantile(0.95)).astype(int)
    df["is_micro_amount"]  = (df["amount"] < 10).astype(int)   # card testing signal
    df["log_amount"]       = np.log1p(df["amount"])
    df["log_distance"]     = np.log1p(df["distance_from_home_km"])
    logger.info("Behavioural features added")
    return df


# ── 4. Device / Location Risk ──────────────────────────────────────────────────
def add_device_location_features(df: pd.DataFrame) -> pd.DataFrame:
    """Combined risk signals from device and location."""
    df = df.copy()
    df["intl_new_device"]    = (df["is_international"] & df["is_new_device"]).astype(int)
    df["far_from_home"]      = (df["distance_from_home_km"] > 500).astype(int)
    df["intl_far_from_home"] = (df["is_international"] & (df["distance_from_home_km"] > 200)).astype(int)
    df["new_acct"]           = (df["user_account_age_days"] < 30).astype(int)
    df["log_account_age"]    = np.log1p(df["user_account_age_days"])
    logger.info("Device/location features added")
    return df


# ── 5. Composite Risk Score ────────────────────────────────────────────────────
def add_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    """Handcrafted composite risk score — useful as an additional feature."""
    df = df.copy()
    df["composite_risk_score"] = (
        df["is_late_night"]
        + df["is_international"]
        + df["is_new_device"]
        + df["is_velocity_burst"]
        + df["is_high_amount"]
        + df.get("intl_new_device", 0)
        + df.get("far_from_home", 0)
        + df.get("new_acct", 0)
    )
    logger.info("Composite risk score added")
    return df


# ── Master pipeline ────────────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_temporal_features(df)
    df = add_velocity_features(df)
    df = add_behavioral_features(df)
    df = add_device_location_features(df)
    df = add_risk_score(df)
    logger.info(f"Feature engineering complete -> {df.shape[1]} total columns")
    return df
