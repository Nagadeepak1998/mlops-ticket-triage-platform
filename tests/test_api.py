from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.model_loader import TicketClassifier
from ml.data import CATEGORIES, generate_synthetic_tickets
from ml.preprocess import prepare_features
from ml.train import evaluate_model, save_model, train_text_classifier


def _write_test_model(path: Path) -> Path:
    df = generate_synthetic_tickets(rows_per_class=8, seed=31)
    texts, labels = prepare_features(df)
    model = train_text_classifier(texts, labels)
    metrics = evaluate_model(model, texts, labels)
    return save_model(model, path, metrics)


def test_health_endpoint_returns_status() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] in {"ok", "degraded"}


def test_predict_endpoint_returns_category_and_confidence(tmp_path: Path) -> None:
    model_path = _write_test_model(tmp_path / "ticket_classifier.joblib")

    with TestClient(app) as client:
        classifier = TicketClassifier(model_path)
        classifier.load()
        client.app.state.classifier = classifier

        response = client.post(
            "/predict",
            json={"text": "I cannot log into my account after resetting my password"},
        )

    payload = response.json()
    assert response.status_code == 200
    assert payload["category"] in CATEGORIES
    assert 0.0 <= payload["confidence"] <= 1.0
    assert set(payload["scores"]) == set(CATEGORIES)


def test_predict_endpoint_validates_short_text() -> None:
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": "short"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"

