"""
main.py
-------
End-to-end fraud detection pipeline.

Steps:
  1. Load & preprocess transaction data
  2. Feature engineering
  3. EDA visualizations
  4. Model training (XGBoost + RF ensemble + SMOTE)
  5. Threshold optimization (target Recall >= 0.95)
  6. Final model evaluation
  7. Save model bundle for Flask API

Usage:
  python main.py               # uses sample data (100K rows, fast)
  python main.py --full        # uses full 6.3M dataset
  python main.py --no-shap     # skip SHAP (saves time)
"""

import argparse, logging, os, sys
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("pipeline.log", mode="w"),
    ],
)
logger = logging.getLogger(__name__)

from src.data_preprocessing  import load_data, validate_schema, clean_data, encode_categoricals, split_and_scale
from src.feature_engineering import engineer_features
from src.visualizations      import run_all_eda
from src.model               import train_model, evaluate_model, save_model
from src.threshold_optimizer import find_optimal_threshold, threshold_analysis_table, plot_threshold_analysis


def run_pipeline(use_full: bool = False, run_shap: bool = True) -> None:
    logger.info("=" * 60)
    logger.info("  PAYMENT FRAUD DETECTION — FULL PIPELINE")
    logger.info("=" * 60)

    data_path = "data/processed/transactions.csv" if use_full else "data/processed/transactions_sample.csv"

    # ── 1. Data ────────────────────────────────────────────────────────────────
    logger.info("\n[1/7] Loading & preprocessing...")
    raw_df = load_data(data_path)
    validate_schema(raw_df)
    clean_df = clean_data(raw_df)

    # ── 2. Feature engineering ─────────────────────────────────────────────────
    logger.info("\n[2/7] Engineering features...")
    feat_df    = engineer_features(clean_df)
    analysis_df = feat_df.copy()

    # ── 3. EDA ─────────────────────────────────────────────────────────────────
    logger.info("\n[3/7] EDA visualizations...")
    run_all_eda(analysis_df)

    # ── 4. Encode + split ──────────────────────────────────────────────────────
    encoded_df = encode_categoricals(feat_df)
    data       = split_and_scale(encoded_df)

    X_train, X_val, X_test = data["X_train"], data["X_val"], data["X_test"]
    y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]
    feature_names          = data["feature_names"]
    txn_ids_test           = data["transaction_ids_test"]

    # ── 5. Model training ──────────────────────────────────────────────────────
    logger.info("\n[4/7] Training ensemble model (XGBoost + Random Forest + SMOTE)...")
    model = train_model(X_train, y_train, X_val, y_val)

    # ── 6. Threshold optimization ──────────────────────────────────────────────
    logger.info("\n[5/7] Optimizing decision threshold...")
    y_proba_val   = model.predict_proba(X_val)[:, 1]
    opt_threshold = find_optimal_threshold(y_val, y_proba_val, target_recall=0.95)
    logger.info(f"Optimal threshold: {opt_threshold:.4f}")

    table = threshold_analysis_table(y_val, y_proba_val)
    plot_threshold_analysis(y_val, y_proba_val, opt_threshold)

    # ── 7. Final evaluation ────────────────────────────────────────────────────
    logger.info("\n[6/7] Final test set evaluation...")
    metrics = evaluate_model(model, X_test, y_test, feature_names, threshold=opt_threshold)

    if run_shap:
        try:
            import shap
            logger.info("Computing SHAP values...")
            xgb_model   = model.named_estimators_["xgb"]
            sample_idx  = np.random.choice(len(X_test), min(300, len(X_test)), replace=False)
            explainer   = shap.TreeExplainer(xgb_model)
            shap_values = explainer.shap_values(X_test[sample_idx])
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10,7))
            sv = shap_values[1] if isinstance(shap_values, list) else shap_values
            shap.summary_plot(sv, X_test[sample_idx], feature_names=feature_names, show=False)
            plt.tight_layout()
            plt.savefig("reports/figures/shap_summary.png", dpi=150, bbox_inches="tight")
            plt.close()
            logger.info("Saved shap_summary.png")
        except ImportError:
            logger.warning("shap not installed — skipping SHAP")
        except Exception as e:
            logger.warning(f"SHAP failed: {e}")

    # ── 8. Save model bundle ───────────────────────────────────────────────────
    logger.info("\n[7/7] Saving model bundle for Flask API...")
    save_model(model, data["scaler"], feature_names, opt_threshold)

    # ── Summary ────────────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("  PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info(f"  ROC-AUC          : {metrics['roc_auc']:.4f}")
    logger.info(f"  Recall (fraud)   : {metrics['recall']:.4f}")
    logger.info(f"  Missed fraud rate: {metrics['missed_fraud_rate']:.4f} (target <0.05)")
    logger.info(f"  Precision        : {metrics['precision']:.4f}")
    logger.info(f"  Threshold used   : {opt_threshold:.4f}")
    logger.info("\n  Saved:")
    logger.info("    models/fraud_detector.pkl")
    logger.info("    reports/figures/*.png")
    logger.info("\n  To start the real-time API:")
    logger.info("    python app/flask_app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fraud Detection Pipeline")
    parser.add_argument("--full",    action="store_true", help="Use full 6.3M dataset")
    parser.add_argument("--no-shap", action="store_true", help="Skip SHAP computation")
    args = parser.parse_args()

    # Auto-generate sample data if missing
    if not os.path.exists("data/processed/transactions_sample.csv"):
        logger.info("No data found — generating synthetic sample...")
        import subprocess
        subprocess.run([sys.executable, "data/generate_data.py"], check=True)

    run_pipeline(use_full=args.full, run_shap=not args.no_shap)
