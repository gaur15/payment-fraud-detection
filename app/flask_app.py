"""
flask_app.py
------------
Real-time fraud detection REST API.

Endpoints:
  GET  /health          — health check
  POST /predict         — score a single transaction
  POST /predict/batch   — score a batch (up to 1000 transactions)
  GET  /stats           — model info and threshold
  POST /explain         — SHAP explanation for a transaction

Run:
  python app/flask_app.py
  # API at http://127.0.0.1:5000
"""

import os, sys, time, logging, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, request, jsonify
from flask_cors import CORS

from app.schemas  import validate_transaction
from app.scorer   import FraudScorer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

app    = Flask(__name__)
CORS(app)

# ── Load model once at startup ─────────────────────────────────────────────────
MODEL_PATH = os.environ.get("MODEL_PATH", "models/fraud_detector.pkl")

try:
    scorer = FraudScorer(MODEL_PATH)
    MODEL_LOADED = True
    logger.info("Model loaded successfully")
except FileNotFoundError:
    scorer       = None
    MODEL_LOADED = False
    logger.warning("Model not found. Run `python main.py` first, then restart the API.")

# Simple in-memory stats counter
_stats = {"total_scored": 0, "fraud_flagged": 0, "api_calls": 0}


# ── Middleware: request timing ─────────────────────────────────────────────────
@app.before_request
def start_timer():
    request.start_time = time.time()

@app.after_request
def log_request(response):
    elapsed = (time.time() - request.start_time) * 1000
    logger.info(f"{request.method} {request.path} -> {response.status_code} ({elapsed:.1f}ms)")
    return response


# ── GET /health ────────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":       "healthy" if MODEL_LOADED else "degraded",
        "model_loaded": MODEL_LOADED,
        "model_path":   MODEL_PATH,
        "api_version":  "1.0.0",
    }), 200 if MODEL_LOADED else 503


# ── POST /predict ──────────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_LOADED:
        return jsonify({"error": "Model not loaded. Run main.py first."}), 503

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON body"}), 400

    errors = validate_transaction(data)
    if errors:
        return jsonify({"error": "Validation failed", "details": errors}), 422

    try:
        result = scorer.score_one(data)
        _stats["total_scored"] += 1
        _stats["fraud_flagged"] += result["is_fraud"]
        _stats["api_calls"]     += 1
        return jsonify(result), 200
    except Exception as e:
        logger.error(f"Scoring error: {e}")
        return jsonify({"error": "Internal scoring error", "detail": str(e)}), 500


# ── POST /predict/batch ────────────────────────────────────────────────────────
@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    if not MODEL_LOADED:
        return jsonify({"error": "Model not loaded."}), 503

    data = request.get_json(silent=True)
    if not data or "transactions" not in data:
        return jsonify({"error": "Body must be {'transactions': [...]}"}), 400

    transactions = data["transactions"]
    if not isinstance(transactions, list) or len(transactions) == 0:
        return jsonify({"error": "transactions must be a non-empty list"}), 400
    if len(transactions) > 1000:
        return jsonify({"error": "Batch size limit is 1000 transactions"}), 400

    # Validate each transaction
    all_errors = {}
    for i, txn in enumerate(transactions):
        errors = validate_transaction(txn)
        if errors:
            all_errors[i] = errors
    if all_errors:
        return jsonify({"error": "Validation failed", "details": all_errors}), 422

    try:
        results = scorer.score_batch(transactions)
        fraud_count = sum(r["is_fraud"] for r in results)
        _stats["total_scored"] += len(results)
        _stats["fraud_flagged"] += fraud_count
        _stats["api_calls"]     += 1
        return jsonify({
            "results":      results,
            "summary": {
                "total":    len(results),
                "fraud":    fraud_count,
                "legit":    len(results) - fraud_count,
                "fraud_%":  round(fraud_count / len(results) * 100, 2),
            }
        }), 200
    except Exception as e:
        logger.error(f"Batch scoring error: {e}")
        return jsonify({"error": "Internal scoring error", "detail": str(e)}), 500


# ── GET /stats ─────────────────────────────────────────────────────────────────
@app.route("/stats", methods=["GET"])
def stats():
    info = {
        "model_loaded":    MODEL_LOADED,
        "total_scored":    _stats["total_scored"],
        "fraud_flagged":   _stats["fraud_flagged"],
        "api_calls":       _stats["api_calls"],
        "fraud_rate":      round(_stats["fraud_flagged"] / max(_stats["total_scored"],1) * 100, 4),
    }
    if MODEL_LOADED:
        info["threshold"]     = scorer.threshold
        info["n_features"]    = len(scorer.feature_names)
    return jsonify(info), 200


# ── POST /explain ──────────────────────────────────────────────────────────────
@app.route("/explain", methods=["POST"])
def explain():
    if not MODEL_LOADED:
        return jsonify({"error": "Model not loaded."}), 503

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON body"}), 400

    errors = validate_transaction(data)
    if errors:
        return jsonify({"error": "Validation failed", "details": errors}), 422

    try:
        import shap, numpy as np
        X = scorer._preprocess([data])

        # Use XGBoost from within the ensemble for SHAP
        xgb_model   = scorer.model.named_estimators_["xgb"]
        explainer   = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(X)

        shap_arr = shap_values[0] if isinstance(shap_values, list) else shap_values[0]
        feature_shap = dict(zip(scorer.feature_names, [round(float(v), 6) for v in shap_arr]))
        top_factors  = sorted(feature_shap.items(), key=lambda x: abs(x[1]), reverse=True)[:10]

        result = scorer.score_one(data)
        result["top_fraud_factors"] = [{"feature": k, "shap_value": v} for k, v in top_factors]
        return jsonify(result), 200
    except ImportError:
        return jsonify({"error": "shap not installed. Run: pip install shap"}), 500
    except Exception as e:
        logger.error(f"Explain error: {e}")
        return jsonify({"error": str(e)}), 500


# ── Error handlers ─────────────────────────────────────────────────────────────
@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found", "available": ["/health","/predict","/predict/batch","/stats","/explain"]}), 404

@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"error": "Method not allowed"}), 405


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port  = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    logger.info(f"Starting Fraud Detection API on port {port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
