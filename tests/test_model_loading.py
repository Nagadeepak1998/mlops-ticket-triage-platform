from pathlib import Path

from app.model_loader import TicketClassifier
from ml.data import CATEGORIES, generate_synthetic_tickets
from ml.preprocess import prepare_features
from ml.train import evaluate_model, save_model, train_text_classifier


def _write_test_model(path: Path) -> Path:
    df = generate_synthetic_tickets(rows_per_class=8, seed=21)
    texts, labels = prepare_features(df)
    model = train_text_classifier(texts, labels)
    metrics = evaluate_model(model, texts, labels)
    return save_model(model, path, metrics)


def test_ticket_classifier_loads_and_predicts(tmp_path: Path) -> None:
    model_path = _write_test_model(tmp_path / "ticket_classifier.joblib")
    classifier = TicketClassifier(model_path)

    classifier.load()
    prediction = classifier.predict("I cannot log into my account after resetting my password")

    assert classifier.is_loaded is True
    assert prediction.category in CATEGORIES
    assert 0.0 <= prediction.confidence <= 1.0
    assert set(prediction.scores) == set(CATEGORIES)

