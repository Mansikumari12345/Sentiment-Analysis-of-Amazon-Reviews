import pytest

from src.predict import DEFAULT_MODEL, SentimentPredictor

pytestmark = pytest.mark.skipif(
    not DEFAULT_MODEL.exists(), reason="train the model first: python -m src.train"
)


@pytest.fixture(scope="module")
def predictor():
    return SentimentPredictor()


def test_predicts_obvious_positive(predictor):
    result = predictor.predict("Fantastic quality, works perfectly, very happy with it.")
    assert result["label"] == "positive"


def test_predicts_obvious_negative(predictor):
    result = predictor.predict("Broke after two days. Total waste of money, terrible.")
    assert result["label"] == "negative"


def test_probabilities_sum_to_one(predictor):
    result = predictor.predict("It is fine, nothing special.")
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-6


def test_confidence_matches_top_class(predictor):
    result = predictor.predict("Great product, exactly what I needed.")
    top = max(result["probabilities"], key=result["probabilities"].get)
    assert result["label"] == top
    assert result["confidence"] == pytest.approx(result["probabilities"][top])


def test_returns_only_known_labels(predictor):
    result = predictor.predict("Delivery was late but the item itself is decent.")
    assert result["label"] in {"negative", "positive"}


def test_empty_text_raises(predictor):
    with pytest.raises(ValueError):
        predictor.predict("   ")


def test_predict_batch(predictor):
    results = predictor.predict_batch(["Loved it", "Hated it"])
    assert len(results) == 2
    assert all("label" in item for item in results)
