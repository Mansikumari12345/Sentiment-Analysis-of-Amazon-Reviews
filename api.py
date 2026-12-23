"""Flask REST API for the review sentiment model.

Run it in its own terminal:

    python api.py

It loads Models/sentiment_model.joblib once at startup and answers:

    GET  /health   - is the API up, and which model is loaded?
    POST /predict  - {"review": "..."} -> label, confidence, per-class scores

Example:

    curl -X POST http://127.0.0.1:5000/predict \
         -H "Content-Type: application/json" \
         -d '{"review": "Works great, very happy with it."}'
"""

import argparse
from pathlib import Path

from flask import Flask, jsonify, request

from src.predict import SentimentPredictor

app = Flask(__name__)

predictor = None
load_error = None


def get_predictor():
    """Load the model on first use, so a missing file gives a clear message."""
    global predictor, load_error
    if predictor is None and load_error is None:
        try:
            predictor = SentimentPredictor()
        except Exception as error:  # noqa: BLE001 - reported to the client
            load_error = str(error)
    return predictor


@app.get("/health")
def health():
    model = get_predictor()
    if model is None:
        return jsonify({"status": "error", "detail": load_error}), 503
    return jsonify(
        {
            "status": "ok",
            "model": model.model_name,
            "labels": model.labels,
            "trained_on_rows": model.trained_on_rows,
        }
    )


@app.post("/predict")
def predict():
    model = get_predictor()
    if model is None:
        return jsonify({"error": "model not loaded", "detail": load_error}), 503

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "send a JSON body like {\"review\": \"...\"}"}), 400

    review = payload.get("review")
    if not isinstance(review, str) or not review.strip():
        return jsonify({"error": "the 'review' field is required and cannot be empty"}), 400

    try:
        result = model.predict(review)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    return jsonify(
        {
            "review": review,
            "label": result["label"],
            "confidence": round(result["confidence"], 4),
            "probabilities": {
                label: round(value, 4) for label, value in result["probabilities"].items()
            },
            "model": model.model_name,
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve the sentiment model over HTTP")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    missing = Path(__file__).resolve().parent / "Models" / "sentiment_model.joblib"
    if not missing.exists():
        raise SystemExit("No saved model. Run this first: python -m src.train")

    print(f"Sentiment API on http://{args.host}:{args.port}  (Ctrl+C to stop)")
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)
