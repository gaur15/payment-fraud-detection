"""
model.py
--------
Trains an XGBoost + Random Forest soft-voting ensemble for fraud detection.
Handles severe class imbalance (~0.5% fraud) via:
  - SMOTE oversampling on training set
  - scale_pos_weight in XGBoost
  - class_weight='balanced' in Random Forest
"""

import numpy as np
import pandas as pd
import logging, os, joblib
from typing import Dict, Tuple

from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    classification_report, confusion_matrix, PrecisionRecallDisplay,
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)
os.makedirs("models", exist_ok=True)
os.makedirs("reports/figures", exist_ok=True)

MODEL_PATH = "models/fraud_detector.pkl"


# ── SMOTE Oversampling ─────────────────────────────────────────────────────────
def apply_smote(X_train: np.ndarray, y_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    SMOTE creates synthetic minority (fraud) samples by interpolating
    between real fraud examples — not just duplicating them.
    Applied ONLY on training data, never on val/test.
    """
    logger.info(f"Before SMOTE: {y_train.sum():,} fraud / {len(y_train):,} total ({y_train.mean():.4%})")
    sm = SMOTE(random_state=42, k_neighbors=5, sampling_strategy=0.10)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    logger.info(f"After  SMOTE: {y_res.sum():,} fraud / {len(y_res):,} total ({y_res.mean():.4%})")
    return X_res, y_res


# ── Model Definition ───────────────────────────────────────────────────────────
def build_ensemble(fraud_ratio: float) -> VotingClassifier:
    """
    Soft-voting ensemble:
      - XGBoost: handles imbalance via scale_pos_weight = (non_fraud / fraud)
      - Random Forest: class_weight='balanced' reweights minority class
    Soft voting averages the predicted probabilities — more reliable than hard voting.
    """
    scale = (1 - fraud_ratio) / fraud_ratio   # e.g. ~200x weight on fraud class

    xgb_clf = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale,   # key imbalance handler
        eval_metric="aucpr",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,
    )

    rf_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    ensemble = VotingClassifier(
        estimators=[("xgb", xgb_clf), ("rf", rf_clf)],
        voting="soft",
        weights=[0.6, 0.4],   # XGBoost gets more weight (better on imbalanced)
    )
    return ensemble


# ── Training ───────────────────────────────────────────────────────────────────
def train_model(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray,   y_val: np.ndarray,
) -> VotingClassifier:
    fraud_ratio = y_train.mean()

    # Apply SMOTE to training only
    X_res, y_res = apply_smote(X_train, y_train)

    model = build_ensemble(fraud_ratio)
    logger.info("Training ensemble (XGBoost + Random Forest)...")
    model.fit(X_res, y_res)

    # Quick validation check
    val_proba = model.predict_proba(X_val)[:, 1]
    val_auprc = average_precision_score(y_val, val_proba)
    logger.info(f"Validation AU-PRC: {val_auprc:.4f}")

    return model


# ── Evaluation ─────────────────────────────────────────────────────────────────
def evaluate_model(
    model: VotingClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list,
    threshold: float = 0.5,
) -> Dict[str, float]:
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred  = (y_proba >= threshold).astype(int)

    metrics = {
        "threshold":         threshold,
        "accuracy":          accuracy_score(y_test, y_pred),
        "precision":         precision_score(y_test, y_pred, zero_division=0),
        "recall":            recall_score(y_test, y_pred, zero_division=0),
        "f1":                f1_score(y_test, y_pred, zero_division=0),
        "roc_auc":           roc_auc_score(y_test, y_proba),
        "average_precision": average_precision_score(y_test, y_proba),
        "missed_fraud_rate": 1 - recall_score(y_test, y_pred, zero_division=0),
    }

    logger.info("\n" + "="*55)
    logger.info(f"FRAUD DETECTION — EVALUATION (threshold={threshold})")
    logger.info("="*55)
    for k, v in metrics.items():
        logger.info(f"  {k.upper():22s}: {v:.4f}")
    logger.info("\n" + classification_report(y_test, y_pred, target_names=["Legit","Fraud"], digits=4))

    _plot_confusion_matrix(y_test, y_pred, threshold)
    _plot_precision_recall(model, X_test, y_test)
    _plot_fraud_score_distribution(y_test, y_proba, threshold)
    _plot_feature_importance(model, feature_names)

    return metrics


# ── Plots ──────────────────────────────────────────────────────────────────────
def _plot_confusion_matrix(y_test, y_pred, threshold):
    fig, ax = plt.subplots(figsize=(6,5))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
                xticklabels=["Legit","Fraud"], yticklabels=["Legit","Fraud"], ax=ax)
    ax.set_title(f"Confusion Matrix (threshold={threshold})")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    # Annotate missed fraud
    total_fraud = y_test.sum()
    missed      = cm[1][0]
    ax.set_xlabel(f"Predicted\n(Missed fraud: {missed}/{total_fraud} = {missed/max(total_fraud,1):.2%})")
    plt.tight_layout()
    plt.savefig("reports/figures/confusion_matrix.png", dpi=150)
    plt.close()


def _plot_precision_recall(model, X_test, y_test):
    fig, ax = plt.subplots(figsize=(7,5))
    PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=ax, name="Ensemble")
    ax.axhline(y=0.95, color="red", linestyle="--", label="Target Recall=0.95")
    ax.set_title("Precision-Recall Curve")
    ax.legend()
    plt.tight_layout()
    plt.savefig("reports/figures/precision_recall_curve.png", dpi=150)
    plt.close()


def _plot_fraud_score_distribution(y_test, y_proba, threshold):
    fig, ax = plt.subplots(figsize=(9,4))
    ax.hist(y_proba[y_test==0], bins=80, alpha=0.6, color="#22C55E", label="Legit", density=True)
    ax.hist(y_proba[y_test==1], bins=80, alpha=0.7, color="#EF4444", label="Fraud", density=True)
    ax.axvline(x=threshold, color="black", linestyle="--", linewidth=1.5, label=f"Threshold={threshold}")
    ax.set_title("Fraud Score Distribution")
    ax.set_xlabel("Predicted Fraud Probability")
    ax.legend()
    plt.tight_layout()
    plt.savefig("reports/figures/fraud_score_distribution.png", dpi=150)
    plt.close()


def _plot_feature_importance(model, feature_names, top_n=20):
    # Extract XGBoost importances from inside the VotingClassifier
    try:
        xgb_model = model.named_estimators_["xgb"]
        imp = pd.Series(xgb_model.feature_importances_, index=feature_names)
        imp = imp.nlargest(top_n).sort_values()
        fig, ax = plt.subplots(figsize=(8,6))
        imp.plot(kind="barh", color="#3B82F6", ax=ax)
        ax.set_title(f"Top {top_n} XGBoost Feature Importances")
        ax.set_xlabel("Importance")
        plt.tight_layout()
        plt.savefig("reports/figures/feature_importance.png", dpi=150)
        plt.close()
    except Exception as e:
        logger.warning(f"Could not plot feature importance: {e}")


# ── Persistence ────────────────────────────────────────────────────────────────
def save_model(model, scaler, feature_names, threshold, path=MODEL_PATH):
    joblib.dump({"model": model, "scaler": scaler,
                 "feature_names": feature_names, "threshold": threshold}, path)
    logger.info(f"Model bundle saved -> {path}")


def load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"No model at '{path}'. Run main.py first.")
    return joblib.load(path)


# ── Prediction ─────────────────────────────────────────────────────────────────
def predict_fraud(model, X: np.ndarray, threshold: float = 0.5):
    proba  = model.predict_proba(X)[:, 1]
    labels = (proba >= threshold).astype(int)
    return labels, proba
