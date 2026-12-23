import pytest

from src.predict import DEFAULT_MODEL

pytestmark = pytest.mark.skipif(
    not DEFAULT_MODEL.exists(), reason="train the model first: python -m src.train"
)


@pytest.fixture(scope="module")
def client():
    from api import app

    app.config.update(TESTING=True)
    return app.test_client()


def test_health_reports_the_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "ok"
    assert body["labels"] == ["negative", "positive"]


def test_predict_returns_label_and_scores(client):
    response = client.post("/predict", json={"review": "Excellent sound, works great."})
    assert response.status_code == 200
    body = response.get_json()
    assert body["label"] in {"negative", "positive"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert set(body["probabilities"]) == {"negative", "positive"}


def test_predict_rejects_empty_review(client):
    response = client.post("/predict", json={"review": "   "})
    assert response.status_code == 400


def test_predict_rejects_missing_field(client):
    response = client.post("/predict", json={})
    assert response.status_code == 400


def test_predict_rejects_non_json_body(client):
    response = client.post("/predict", data="not json", content_type="text/plain")
    assert response.status_code == 400
