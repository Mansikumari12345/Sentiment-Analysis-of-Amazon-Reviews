"""Load the saved model and predict the sentiment of a review.

The Flask API (api.py) uses this class. Nothing else loads the model, so the
API and the Streamlit client always agree on the answer.
"""

from pathlib import Path

import joblib
import numpy as np

from src.preprocess import clean_text

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "Models" / "sentiment_model.joblib"


class SentimentPredictor:
    def __init__(self, model_path: Path = DEFAULT_MODEL):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"No saved model at {self.model_path}. Run: python -m src.train"
            )
        bundle = joblib.load(self.model_path)
        self.pipeline = bundle["pipeline"]
        self.labels = list(bundle["labels"])
        self.model_name = bundle.get("model_name", "model")
        self.trained_on_rows = bundle.get("trained_on_rows")

    def _probabilities(self, text: str) -> np.ndarray:
        """Per-class scores that sum to 1, in the order of self.labels.

        Models with predict_proba give real probabilities. Linear SVM only gives
        a decision score, so a sigmoid turns it into a comparable score; it ranks
        the classes correctly but is not a calibrated probability.
        """
        classifier = self.pipeline.named_steps["clf"]
        if hasattr(classifier, "predict_proba"):
            return self.pipeline.predict_proba([text])[0]

        scores = np.atleast_1d(self.pipeline.decision_function([text])[0]).astype(float)
        if scores.size == 1:  # binary margin: one score, not one per class
            positive = 1.0 / (1.0 + np.exp(-scores[0]))
            return np.array([1.0 - positive, positive])
        exponent = np.exp(scores - scores.max())
        return exponent / exponent.sum()

    def predict(self, text: str) -> dict:
        if not isinstance(text, str) or clean_text(text) == "":
            raise ValueError("No usable text: the review is empty after cleaning.")
        probabilities = self._probabilities(text)
        order = int(np.argmax(probabilities))
        return {
            "label": self.labels[order],
            "confidence": float(probabilities[order]),
            "probabilities": {
                label: float(value) for label, value in zip(self.labels, probabilities)
            },
        }

    def predict_batch(self, texts) -> list:
        return [self.predict(text) for text in texts]
