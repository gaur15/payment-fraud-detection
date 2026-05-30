"""
threshold_optimizer.py
----------------------
Finds the optimal classification threshold for fraud detection.

Why this matters:
  Default threshold = 0.5 is designed for balanced classes.
  Fraud data is 0.5% fraud — we MUST lower the threshold to catch more fraud.
  The cost of missing fraud >> cost of a false alarm.

Strategy:
  - Plot full Precision-Recall curve
  - Find threshold where Recall >= 0.95 (catch 95% of fraud = miss <5%)
  - Among all such thresholds, pick the one with highest Precision (fewest false alarms)
"""

import numpy as np
import pandas as pd
import logging, os
from sklearn.metrics import precision_recall_curve, f1_score, fbeta_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)
os.makedirs("reports/figures", exist_ok=True)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    target_recall: float = 0.95,
) -> float:
    """
    Returns the threshold that achieves target_recall while maximizing precision.
    If target_recall is impossible, returns the threshold at maximum F2 score
    (F2 weights recall 2x more than precision — standard for fraud detection).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)

    # Candidate thresholds where recall >= target
    # Note: precision_recall_curve returns arrays where last element has no threshold
    mask = recall[:-1] >= target_recall
    if mask.any():
        candidates   = thresholds[mask]
        prec_at_mask = precision[:-1][mask]
        best_idx     = np.argmax(prec_at_mask)
        opt_threshold = float(candidates[best_idx])
        logger.info(
            f"Threshold={opt_threshold:.4f} | "
            f"Precision={prec_at_mask[best_idx]:.4f} | "
            f"Recall={target_recall:.2f} (target met)"
        )
    else:
        # Fall back to best F2 score
        logger.warning(f"Target recall {target_recall} not achievable — using best F2 threshold")
        f2_scores    = (1 + 2**2) * (precision[:-1] * recall[:-1]) / (2**2 * precision[:-1] + recall[:-1] + 1e-9)
        best_idx     = np.argmax(f2_scores)
        opt_threshold = float(thresholds[best_idx])
        logger.info(
            f"Best F2 threshold={opt_threshold:.4f} | "
            f"F2={f2_scores[best_idx]:.4f}"
        )

    return opt_threshold


def threshold_analysis_table(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: list = None,
) -> pd.DataFrame:
    """Returns a table of metrics at multiple thresholds for inspection."""
    if thresholds is None:
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    rows = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        from sklearn.metrics import precision_score, recall_score, f1_score
        rows.append({
            "threshold":       t,
            "precision":       round(precision_score(y_true, y_pred, zero_division=0), 4),
            "recall":          round(recall_score(y_true, y_pred, zero_division=0), 4),
            "f1":              round(f1_score(y_true, y_pred, zero_division=0), 4),
            "missed_fraud_%":  round((1 - recall_score(y_true, y_pred, zero_division=0)) * 100, 2),
            "false_alarms":    int(((y_pred==1) & (y_true==0)).sum()),
            "caught_fraud":    int(((y_pred==1) & (y_true==1)).sum()),
        })
    df = pd.DataFrame(rows)
    logger.info("\n" + df.to_string(index=False))
    return df


def plot_threshold_analysis(y_true: np.ndarray, y_proba: np.ndarray, opt_threshold: float) -> None:
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # PR curve
    axes[0].plot(recall, precision, color="#3B82F6", lw=2)
    axes[0].axhline(y=0.95, color="red", ls="--", label="Target recall=0.95")
    axes[0].set_title("Precision vs Recall Curve")
    axes[0].set_xlabel("Recall (Fraud Caught %)")
    axes[0].set_ylabel("Precision")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Metrics vs threshold
    ts = thresholds
    prec_arr = precision[:-1]
    rec_arr  = recall[:-1]
    axes[1].plot(ts, prec_arr, label="Precision", color="#22C55E")
    axes[1].plot(ts, rec_arr,  label="Recall",    color="#EF4444")
    axes[1].axvline(x=opt_threshold, color="black", ls="--", lw=1.5,
                    label=f"Optimal={opt_threshold:.3f}")
    axes[1].axhline(y=0.95, color="#EF4444", ls=":", alpha=0.5, label="Target recall")
    axes[1].set_title("Precision & Recall vs Threshold")
    axes[1].set_xlabel("Threshold")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("reports/figures/threshold_analysis.png", dpi=150)
    plt.close()
    logger.info("Saved threshold_analysis.png")
