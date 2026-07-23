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


def test_quality_evaluate_endpoint_returns_gate_decision(tmp_path: Path) -> None:
    model_path = _write_test_model(tmp_path / "ticket_classifier.joblib")

    with TestClient(app) as client:
        classifier = TicketClassifier(model_path)
        classifier.load()
        client.app.state.classifier = classifier

        response = client.post(
            "/quality/evaluate",
            json={
                "thresholds": {"min_confidence": 0.0},
                "examples": [
                    {
                        "text": "I was charged twice for this month's subscription invoice.",
                        "expected_category": "billing",
                    },
                    {
                        "text": "The API is timing out and the dashboard shows server errors.",
                        "expected_category": "technical_issue",
                    },
                    {
                        "text": "I cannot log into my account after the password reset.",
                        "expected_category": "account_access",
                    },
                    {
                        "text": "Please add a PDF export option to analytics reports.",
                        "expected_category": "feature_request",
                    },
                    {
                        "text": "I have a general question about the documentation page.",
                        "expected_category": "other",
                    },
                ],
            },
        )

    payload = response.json()
    assert response.status_code == 200
    assert payload["status"] == "pass"
    assert payload["reviewed_tickets"] == 5
    assert payload["failed_tickets"] == 0


def test_routing_review_endpoint_returns_batch_queue_decisions(tmp_path: Path) -> None:
    model_path = _write_test_model(tmp_path / "ticket_classifier.joblib")

    with TestClient(app) as client:
        classifier = TicketClassifier(model_path)
        classifier.load()
        client.app.state.classifier = classifier

        response = client.post(
            "/routing/review",
            json={
                "policy": {
                    "min_auto_route_confidence": 0.0,
                    "priority_review_confidence": 1.0,
                },
                "tickets": [
                    {
                        "ticket_id": "SUP-101",
                        "text": "I was charged twice for this month's subscription invoice.",
                        "priority": "normal",
                        "customer_tier": "standard",
                    },
                    {
                        "ticket_id": "SUP-102",
                        "text": "Urgent: the API is timing out and our dashboard is down.",
                        "priority": "high",
                        "customer_tier": "enterprise",
                    },
                ],
            },
        )

    payload = response.json()
    assert response.status_code == 200
    assert payload["status"] == "review"
    assert payload["reviewed_tickets"] == 2
    assert payload["priority_review_tickets"] == 1
    assert payload["routed_tickets"][0]["queue"]


def test_artifact_promotion_endpoint_returns_ready_decision() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/artifacts/promotion-review",
            json={
                "reference_time": "2026-07-23T16:00:00Z",
                "evidence": {
                    "model_version": "20260723150000",
                    "model_sha256": "a" * 64,
                    "dataset_sha256": "b" * 64,
                    "metrics_sha256": "c" * 64,
                    "quality_report_sha256": "d" * 64,
                    "source_commit": "e" * 40,
                    "quality_status": "pass",
                    "trained_by": "ml-training-pipeline",
                    "approved_by": "platform-release-manager",
                    "approval_ticket": "CHG-2026-0723",
                    "approved_at": "2026-07-23T15:00:00Z",
                    "target_environment": "staging",
                },
            },
        )

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
