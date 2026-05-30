"""Tests for model training, evaluation, and persistence."""
import sys, os, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
from sklearn.datasets import make_classification
from src.model import train_model, evaluate_model, save_model, load_model, predict_fraud


@pytest.fixture
def fraud_data():
    X, y = make_classification(
        n_samples=1000, n_features=20, n_informative=10,
        random_state=42, weights=[0.97, 0.03]   # simulate 3% fraud
    )
    s = int(0.7*len(X)); v = int(0.85*len(X))
    return {
        "X_train": X[:s],  "y_train": y[:s],
        "X_val":   X[s:v], "y_val":   y[s:v],
        "X_test":  X[v:],  "y_test":  y[v:],
        "feature_names": [f"f{i}" for i in range(20)],
    }


def test_train_returns_fitted_model(fraud_data):
    d = fraud_data
    model = train_model(d["X_train"], d["y_train"], d["X_val"], d["y_val"])
    assert hasattr(model, "predict_proba")


def test_train_output_shape(fraud_data):
    d = fraud_data
    model = train_model(d["X_train"], d["y_train"], d["X_val"], d["y_val"])
    proba = model.predict_proba(d["X_test"])
    assert proba.shape == (len(d["X_test"]), 2)
    assert (proba >= 0).all() and (proba <= 1).all()


def test_evaluate_returns_all_metrics(fraud_data):
    d = fraud_data
    model   = train_model(d["X_train"], d["y_train"], d["X_val"], d["y_val"])
    metrics = evaluate_model(model, d["X_test"], d["y_test"], d["feature_names"])
    for key in ["accuracy","precision","recall","f1","roc_auc","missed_fraud_rate"]:
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.0


def test_roc_auc_above_random(fraud_data):
    d = fraud_data
    model   = train_model(d["X_train"], d["y_train"], d["X_val"], d["y_val"])
    metrics = evaluate_model(model, d["X_test"], d["y_test"], d["feature_names"])
    assert metrics["roc_auc"] > 0.5


def test_predict_fraud_proba_range(fraud_data):
    d = fraud_data
    model       = train_model(d["X_train"], d["y_train"], d["X_val"], d["y_val"])
    labels, proba = predict_fraud(model, d["X_test"])
    assert ((proba >= 0) & (proba <= 1)).all()
    assert set(labels).issubset({0, 1})


def test_save_load_model(fraud_data):
    d     = fraud_data
    model = train_model(d["X_train"], d["y_train"], d["X_val"], d["y_val"])
    scaler = None   # simplified — scorer handles scaler separately
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
        path = f.name
    try:
        save_model(model, scaler, d["feature_names"], threshold=0.3, path=path)
        bundle = load_model(path)
        assert "model" in bundle and "threshold" in bundle
        preds_orig   = model.predict(d["X_test"])
        preds_loaded = bundle["model"].predict(d["X_test"])
        np.testing.assert_array_equal(preds_orig, preds_loaded)
    finally:
        os.unlink(path)
