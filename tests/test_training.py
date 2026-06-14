from ml.data import generate_synthetic_tickets
from ml.preprocess import prepare_features
from ml.train import evaluate_model, train_text_classifier


def test_training_helpers_produce_metrics() -> None:
    df = generate_synthetic_tickets(rows_per_class=8, seed=11)
    texts, labels = prepare_features(df)

    model = train_text_classifier(texts, labels)
    metrics = evaluate_model(model, texts, labels)

    assert metrics["accuracy"] >= 0.8
    assert metrics["macro_f1"] >= 0.8
    assert "classification_report" in metrics

