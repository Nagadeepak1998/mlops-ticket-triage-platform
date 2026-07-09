from pathlib import Path

from app.model_loader import TicketClassifier
from ml.data import CATEGORIES, generate_synthetic_tickets
from ml.preprocess import prepare_features
from ml.quality_gate import (
    LabeledTicket,
    QualityThresholds,
    evaluate_quality_gate,
    load_manifest,
    render_markdown,
)
from ml.train import evaluate_model, save_model, train_text_classifier


def _write_test_model(path: Path) -> Path:
    df = generate_synthetic_tickets(rows_per_class=8, seed=41)
    texts, labels = prepare_features(df)
    model = train_text_classifier(texts, labels)
    metrics = evaluate_model(model, texts, labels)
    return save_model(model, path, metrics)


def test_quality_gate_passes_clean_labeled_set(tmp_path: Path) -> None:
    model_path = _write_test_model(tmp_path / "ticket_classifier.joblib")
    classifier = TicketClassifier(model_path)
    classifier.load()
    examples = [
        LabeledTicket(
            text="I was charged twice for this month's subscription invoice.",
            expected_category="billing",
        ),
        LabeledTicket(
            text="The API is timing out and the dashboard shows server errors.",
            expected_category="technical_issue",
        ),
        LabeledTicket(
            text="I cannot log into my account after the password reset.",
            expected_category="account_access",
        ),
        LabeledTicket(
            text="Please add a PDF export option to analytics reports.",
            expected_category="feature_request",
        ),
        LabeledTicket(
            text="I have a general question about the documentation page.",
            expected_category="other",
        ),
    ]

    report = evaluate_quality_gate(classifier, examples, QualityThresholds(min_confidence=0.0))

    assert report.status == "pass"
    assert report.reviewed_tickets == len(examples)
    assert report.failed_tickets == 0
    assert set(report.category_recall) == set(CATEGORIES)


def test_quality_gate_blocks_when_expected_labels_are_wrong(tmp_path: Path) -> None:
    model_path = _write_test_model(tmp_path / "ticket_classifier.joblib")
    classifier = TicketClassifier(model_path)
    classifier.load()
    examples = [
        LabeledTicket(
            text="I was charged twice for this month's subscription invoice.",
            expected_category="technical_issue",
        ),
        LabeledTicket(
            text="The API is timing out and the dashboard shows server errors.",
            expected_category="billing",
        ),
    ]

    report = evaluate_quality_gate(classifier, examples, QualityThresholds(min_confidence=0.0))

    assert report.status == "block"
    assert report.failed_tickets == 2
    assert report.findings
    assert "BLOCK" in render_markdown(report)


def test_quality_manifest_loader_reads_examples() -> None:
    examples, thresholds = load_manifest("samples/quality_gate_manifest.json")

    assert len(examples) == 10
    assert thresholds.min_accuracy == 0.9
