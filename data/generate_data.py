"""
generate_data.py
----------------
Generates realistic synthetic payment transaction data.
Fraud rate ~0.5% — highly imbalanced, like real payment systems.

Run: python data/generate_data.py
Outputs:
  data/processed/transactions_sample.csv   (100K rows — fast dev)
  data/processed/transactions.csv          (6.3M rows — full pipeline)
"""

import numpy as np
import pandas as pd
import os, time

SEED = 42
np.random.seed(SEED)

N_SAMPLE = 100_000
N_FULL   = 6_300_000
CHUNK    = 500_000

MERCHANT_CATEGORIES = [
    "grocery","restaurant","electronics","clothing","fuel",
    "travel","entertainment","pharmacy","online_retail","utilities",
]
DEVICE_TYPES    = ["mobile","desktop","tablet","pos_terminal"]
PAYMENT_METHODS = ["card","upi","netbanking","wallet"]
CATEGORY_RISK   = {
    "electronics":0.35,"travel":0.30,"online_retail":0.25,
    "entertainment":0.20,"clothing":0.15,"restaurant":0.05,
    "grocery":0.03,"fuel":0.05,"pharmacy":0.03,"utilities":0.02,
}


def generate_transactions(n: int, seed_offset: int = 0) -> pd.DataFrame:
    np.random.seed(SEED + seed_offset)
    t0 = time.time()

    transaction_ids = [f"TXN_{str(i+seed_offset).zfill(8)}" for i in range(1, n+1)]
    user_ids        = np.random.randint(1, max(n//5, 2), n)

    timestamps = pd.to_datetime("2024-01-01") + pd.to_timedelta(
        np.random.uniform(0, 365*24*3600, n), unit="s"
    )
    hour_of_day = timestamps.hour.values
    day_of_week = timestamps.dayofweek.values
    month       = timestamps.month.values

    amount            = np.round(np.clip(np.random.lognormal(4.5,1.5,n), 1.0, 500_000.0), 2)
    merchant_category = np.random.choice(MERCHANT_CATEGORIES, n)
    device_type       = np.random.choice(DEVICE_TYPES, n, p=[0.55,0.25,0.10,0.10])
    payment_method    = np.random.choice(PAYMENT_METHODS, n, p=[0.50,0.25,0.15,0.10])
    is_international  = (np.random.uniform(0,1,n) < 0.08).astype(int)

    user_account_age_days   = np.random.randint(1, 3650, n)
    transactions_last_1h    = np.random.poisson(0.5, n)
    transactions_last_24h   = np.random.poisson(4.0, n)
    amount_last_24h         = np.round(np.clip(np.random.lognormal(6.0,1.5,n),0,None), 2)
    distinct_merchants_24h  = np.random.randint(1, 10, n)
    is_new_device           = (np.random.uniform(0,1,n) < 0.05).astype(int)
    distance_from_home_km   = np.round(np.abs(np.random.lognormal(2.0,2.0,n)), 2)

    cat_risk      = np.vectorize(CATEGORY_RISK.get)(merchant_category)
    is_late_night = ((hour_of_day >= 0) & (hour_of_day <= 5)).astype(float)
    is_new_acct   = (user_account_age_days < 30).astype(float)
    high_velocity = (transactions_last_1h >= 3).astype(float)
    high_amount   = (amount > 10_000).astype(float)

    fraud_score = (
        0.25 * cat_risk
        + 0.20 * is_international
        + 0.15 * is_late_night
        + 0.15 * is_new_device
        + 0.10 * is_new_acct
        + 0.10 * high_velocity
        + 0.05 * high_amount
        - 0.10 * (user_account_age_days > 365).astype(float)
        + np.random.normal(0, 0.03, n)
    )
    fraud_prob = 1 / (1 + np.exp(-8*(fraud_score - 0.55)))
    fraud_prob = np.clip(fraud_prob * 0.015, 0, 1)
    is_fraud   = (np.random.uniform(0,1,n) < fraud_prob).astype(int)

    print(f"  {n:>9,} rows | fraud={is_fraud.mean():.4%} | {time.time()-t0:.1f}s")

    return pd.DataFrame({
        "transaction_id":         transaction_ids,
        "user_id":                user_ids,
        "timestamp":              timestamps,
        "hour_of_day":            hour_of_day,
        "day_of_week":            day_of_week,
        "month":                  month,
        "amount":                 amount,
        "merchant_category":      merchant_category,
        "device_type":            device_type,
        "payment_method":         payment_method,
        "is_international":       is_international,
        "user_account_age_days":  user_account_age_days,
        "transactions_last_1h":   transactions_last_1h,
        "transactions_last_24h":  transactions_last_24h,
        "amount_last_24h":        amount_last_24h,
        "distinct_merchants_24h": distinct_merchants_24h,
        "is_new_device":          is_new_device,
        "distance_from_home_km":  distance_from_home_km,
        "is_fraud":               is_fraud,
    })


if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)

    print("Generating SAMPLE (100K rows)...")
    sample = generate_transactions(N_SAMPLE)
    sample.to_csv("data/processed/transactions_sample.csv", index=False)
    print(f"Saved -> data/processed/transactions_sample.csv\n")

    print(f"Generating FULL dataset ({N_FULL:,} rows in {N_FULL//CHUNK} chunks)...")
    first = True
    total_fraud = 0
    for i, start in enumerate(range(0, N_FULL, CHUNK)):
        chunk_n = min(CHUNK, N_FULL - start)
        chunk   = generate_transactions(chunk_n, seed_offset=start)
        total_fraud += chunk["is_fraud"].sum()
        chunk.to_csv("data/processed/transactions.csv",
                     mode="w" if first else "a", header=first, index=False)
        first = False
    print(f"\nFull dataset saved -> data/processed/transactions.csv")
    print(f"Total fraud: {total_fraud:,} / {N_FULL:,} ({total_fraud/N_FULL:.4%})")
