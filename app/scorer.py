"""
scorer.py
---------
Loads the trained model bundle and scores individual transactions
or batches. Used by flask_app.py.

The scorer converts a raw JSON transaction dict into a feature vector,
applies the same preprocessing as training, and returns a risk score + decision.
"""

import numpy as np
import pandas as pd
import logging
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import load_model
from src.feature_engineering import engineer_features

logger = logging.getLogger(__name__)

# Risk label thresholds
RISK_LABELS = {
    (0.00, 0.30): ("LOW",      "Transaction appears legitimate. No action needed."),
    (0.30, 0.60): ("MEDIUM",   "Moderate fraud risk. Consider soft verification."),
    (0.60, 0.85): ("HIGH",     "High fraud risk. Recommend step-up authentication."),
    (0.85, 1.01): ("CRITICAL", "Very high fraud risk. Block and alert fraud team."),
}


def get_risk_label(score: float) -> tuple:
    for (lo, hi), (label, message) in RISK_LABELS.items():
        if lo <= score < hi:
            return label, message
    return "UNKNOWN", "Could not determine risk level."


class FraudScorer:
    """
    Stateful scorer: loads model once on init, then scores transactions fast.
    """

    def __init__(self, model_path: str = "models/fraud_detector.pkl"):
        bundle = load_model(model_path)
        self.model         = bundle["model"]
        self.scaler        = bundle["scaler"]
        self.feature_names = bundle["feature_names"]
        self.threshold     = bundle["threshold"]
        logger.info(f"FraudScorer loaded | threshold={self.threshold:.4f} | features={len(self.feature_names)}")

    def _preprocess(self, transactions: list) -> np.ndarray:
        """
        Convert list of transaction dicts to a scaled feature matrix.
        Applies the same feature engineering and scaling as training.
        """
        df = pd.DataFrame(transactions)

        # Add placeholder columns needed by engineer_features
        for col in ["month"]:
            if col not in df.columns:
                df[col] = 1

        # Feature engineering (same as training pipeline)
        df = engineer_features(df)

        # One-hot encode categoricals
        cat_cols = ["merchant_category", "device_type", "payment_method"]
        df = pd.get_dummies(df, columns=[c for c in cat_cols if c in df.columns])

        # Align to trained feature set — add missing cols as 0, drop extra
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        df = df[self.feature_names]

        # Replace any NaN/Inf that slipped through
        df.replace([np.inf, -np.inf], 0, inplace=True)
        df.fillna(0, inplace=True)

        return self.scaler.transform(df.values)

    def score_one(self, transaction: dict) -> dict:
        """Score a single transaction dict. Returns full result dict."""
        X      = self._preprocess([transaction])
        proba  = float(self.model.predict_proba(X)[0, 1])
        is_fraud = int(proba >= self.threshold)
        risk_label, message = get_risk_label(proba)

        return {
            "transaction_id": transaction.get("transaction_id", "UNKNOWN"),
            "fraud_score":    round(proba, 6),
            "is_fraud":       is_fraud,
            "risk_level":     risk_label,
            "message":        message,
            "threshold_used": self.threshold,
        }

    def score_batch(self, transactions: list) -> list:
        """Score a list of transaction dicts. Returns list of result dicts."""
        X      = self._preprocess(transactions)
        probas = self.model.predict_proba(X)[:, 1]
        results = []
        for i, (txn, proba) in enumerate(zip(transactions, probas)):
            is_fraud = int(proba >= self.threshold)
            risk_label, message = get_risk_label(float(proba))
            results.append({
                "transaction_id": txn.get("transaction_id", f"TXN_{i}"),
                "fraud_score":    round(float(proba), 6),
                "is_fraud":       is_fraud,
                "risk_level":     risk_label,
                "message":        message,
            })
        return results
