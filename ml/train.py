"""Training pipeline for the support ticket text classifier."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ml.data import CATEGORIES, load_or_generate_dataset
from ml.preprocess import prepare_features


@dataclass(frozen=True)
class TrainingConfig:
    data_path: Path = Path("data/generated/support_tickets.csv")
    model_path: Path = Path("models/ticket_classifier.joblib")
    metrics_path: Path = Path("reports/training_metrics.json")
    rows_per_class: int = 120
    test_size: float = 0.2
    random_state: int = 42
    force_generate: bool = True


def train_text_classifier(texts: list[str], labels: list[str]) -> Pipeline:
    if not texts or not labels:
        raise ValueError("Training texts and labels must not be empty")
    if len(texts) != len(labels):
        raise ValueError("Training texts and labels must have the same length")

    model = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(texts, labels)
    return model


def evaluate_model(model: Pipeline, texts: list[str], labels: list[str]) -> dict[str, Any]:
    predictions = model.predict(texts)
    return {
        "accuracy": round(float(accuracy_score(labels, predictions)), 6),
        "macro_f1": round(float(f1_score(labels, predictions, average="macro")), 6),
        "classification_report": classification_report(
            labels,
            predictions,
            labels=list(CATEGORIES),
            output_dict=True,
            zero_division=0,
        ),
    }


def save_model(
    model: Pipeline,
    path: Path | str,
    metrics: dict[str, Any],
    config: TrainingConfig | None = None,
) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "model_version": datetime.now(UTC).strftime("%Y%m%d%H%M%S"),
        "trained_at": datetime.now(UTC).isoformat(),
        "classes": [str(value) for value in model.classes_],
        "metrics": {
            "accuracy": metrics.get("accuracy"),
            "macro_f1": metrics.get("macro_f1"),
        },
    }
    if config is not None:
        metadata["training_config"] = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(config).items()
        }

    joblib.dump({"model": model, "metadata": metadata}, output_path)
    return output_path


def save_metrics(metrics: dict[str, Any], path: Path | str) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    return output_path


def train_pipeline(config: TrainingConfig) -> dict[str, Any]:
    df = load_or_generate_dataset(
        config.data_path,
        rows_per_class=config.rows_per_class,
        seed=config.random_state,
        force_generate=config.force_generate,
    )
    texts, labels = prepare_features(df)

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=labels,
    )

    model = train_text_classifier(train_texts, train_labels)
    metrics = evaluate_model(model, test_texts, test_labels)
    metrics["dataset"] = {
        "path": str(config.data_path),
        "total_rows": len(df),
        "train_rows": len(train_texts),
        "test_rows": len(test_texts),
        "classes": list(CATEGORIES),
    }

    save_model(model, config.model_path, metrics, config)
    save_metrics(metrics, config.metrics_path)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the ticket triage classifier")
    parser.add_argument("--data-path", default="data/generated/support_tickets.csv")
    parser.add_argument("--model-path", default="models/ticket_classifier.joblib")
    parser.add_argument("--metrics-path", default="reports/training_metrics.json")
    parser.add_argument("--rows-per-class", type=int, default=120)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--reuse-data", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        data_path=Path(args.data_path),
        model_path=Path(args.model_path),
        metrics_path=Path(args.metrics_path),
        rows_per_class=args.rows_per_class,
        test_size=args.test_size,
        random_state=args.random_state,
        force_generate=not args.reuse_data,
    )
    metrics = train_pipeline(config)
    print(
        "Training complete: "
        f"accuracy={metrics['accuracy']:.3f} "
        f"macro_f1={metrics['macro_f1']:.3f} "
        f"model={config.model_path}"
    )


if __name__ == "__main__":
    main()

