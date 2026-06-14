"""Run one local prediction against a saved model artifact."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.model_loader import TicketClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test local model loading and prediction")
    parser.add_argument("--model-path", default="models/ticket_classifier.joblib")
    parser.add_argument(
        "--text",
        default="I cannot log into my account after resetting my password",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    classifier = TicketClassifier(Path(args.model_path))
    classifier.load()
    prediction = classifier.predict(args.text)
    print(
        f"category={prediction.category} "
        f"confidence={prediction.confidence:.4f} "
        f"scores={prediction.scores}"
    )


if __name__ == "__main__":
    main()

