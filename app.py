"""
Fraud Detection REST API
---------------------------
Flask app exposing endpoints to score transactions in real time.

Endpoints:
  GET  /health              -> service health check
  POST /score                -> score a single transaction
  POST /score/batch          -> score a list of transactions

Run:
  python3 app.py
Then:
  curl -X POST http://localhost:5000/score -H "Content-Type: application/json" -d '{...}'
"""

from flask import Flask, request, jsonify
from src.predict import FraudDetector

app = Flask(__name__)
detector = FraudDetector()

REQUIRED_FIELDS = [
    "user_id", "timestamp", "amount", "merchant_category",
    "country", "is_foreign", "device_known", "distance_from_home_km",
]


def validate_transaction(tx: dict):
    missing = [f for f in REQUIRED_FIELDS if f not in tx]
    if missing:
        return f"Missing required fields: {missing}"
    return None


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "fraud-detection-api"})


@app.route("/score", methods=["POST"])
def score():
    payload = request.get_json(force=True, silent=True)
    if payload is None:
        return jsonify({"error": "Invalid or missing JSON body"}), 400

    error = validate_transaction(payload)
    if error:
        return jsonify({"error": error}), 400

    try:
        result = detector.score_transaction(payload)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/score/batch", methods=["POST"])
def score_batch():
    payload = request.get_json(force=True, silent=True)
    if not payload or "transactions" not in payload:
        return jsonify({"error": "Expected JSON body: {'transactions': [...]}"}), 400

    results = []
    for i, tx in enumerate(payload["transactions"]):
        error = validate_transaction(tx)
        if error:
            results.append({"index": i, "error": error})
            continue
        try:
            results.append({"index": i, **detector.score_transaction(tx)})
        except Exception as e:
            results.append({"index": i, "error": str(e)})

    return jsonify({"results": results})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
