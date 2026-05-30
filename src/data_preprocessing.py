"""
data_preprocessing.py
---------------------
Load, validate, clean, encode, and split transaction data.
Handles the extreme class imbalance (fraud ~0.5%) via SMOTE in model.py.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import logging, os

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

CATEGORICAL_COLS = ["merchant_category", "device_type", "payment_method"]
NUMERIC_COLS = [
    "amount", "hour_of_day", "day_of_week", "month",
    "is_international", "user_account_age_days",
    "transactions_last_1h", "transactions_last_24h", "amount_last_24h",
    "distinct_merchants_24h", "is_new_device", "distance_from_home_km",
]
TARGET = "is_fraud"
ID_COLS = ["transaction_id", "user_id", "timestamp"]


def load_data(path: str = "data/processed/transactions_sample.csv") -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"No data at '{path}'. Run: python data/generate_data.py")
    df = pd.read_csv(path, parse_dates=["timestamp"])
    logger.info(f"Loaded {len(df):,} rows | Fraud rate: {df[TARGET].mean():.4%}")
    return df


def validate_schema(df: pd.DataFrame) -> None:
    required = CATEGORICAL_COLS + NUMERIC_COLS + [TARGET] + ID_COLS
    missing  = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    assert df[TARGET].isin([0,1]).all(), "Target must be 0/1"
    logger.info("Schema validation passed")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop duplicates on transaction ID
    before = len(df)
    df.drop_duplicates(subset="transaction_id", inplace=True)
    logger.info(f"Dropped {before-len(df)} duplicate transactions")

    # Null handling
    for col in NUMERIC_COLS:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)
    for col in CATEGORICAL_COLS:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)

    # Clip outliers (amount and distance especially)
    for col in ["amount", "amount_last_24h", "distance_from_home_km"]:
        lo, hi = df[col].quantile(0.001), df[col].quantile(0.999)
        df[col] = df[col].clip(lo, hi)

    # Sanity checks
    df = df[df["amount"] > 0]
    df = df[df["hour_of_day"].between(0, 23)]

    logger.info(f"Clean complete. Rows: {len(df):,}")
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=False)
    logger.info(f"After encoding: {df.shape[1]} columns")
    return df


def split_and_scale(
    df: pd.DataFrame,
    test_size: float = 0.20,
    val_size: float = 0.10,
    random_state: int = 42,
) -> dict:
    drop_cols   = ID_COLS + [TARGET]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols].values
    y = df[TARGET].values
    ids = df["transaction_id"].values

    X_train, X_temp, y_train, y_temp, ids_train, ids_temp = train_test_split(
        X, y, ids, test_size=test_size+val_size, random_state=random_state, stratify=y
    )
    val_ratio = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test, ids_val, ids_test = train_test_split(
        X_temp, y_temp, ids_temp, test_size=1-val_ratio, random_state=random_state, stratify=y_temp
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    logger.info(f"Split -> train={len(X_train):,} val={len(X_val):,} test={len(X_test):,}")
    logger.info(f"Train fraud rate: {y_train.mean():.4%} | Test fraud rate: {y_test.mean():.4%}")

    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "scaler": scaler, "feature_names": feature_cols,
        "transaction_ids_test": ids_test,
    }


def run_preprocessing(path: str = "data/processed/transactions_sample.csv") -> dict:
    df = load_data(path)
    validate_schema(df)
    df = clean_data(df)
    df = encode_categoricals(df)
    return split_and_scale(df)
