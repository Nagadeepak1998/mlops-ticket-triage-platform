"""Model artifact loading and prediction wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib


class ModelLoadError(RuntimeError):
    """Raised when the model artifact cannot be loaded or used."""


@dataclass(frozen=True)
class Prediction:
    category: str
    confidence: float
    scores: dict[str, float]


class TicketClassifier:
    def __init__(self, model_path: Path | str) -> None:
        self.model_path = Path(model_path)
        self._model: Any | None = None
        self._metadata: dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def load(self) -> None:
        if not self.model_path.exists():
            raise ModelLoadError(f"Model artifact not found at {self.model_path}")

        artifact = joblib.load(self.model_path)
        if isinstance(artifact, dict) and "model" in artifact:
            self._model = artifact["model"]
            self._metadata = artifact.get("metadata", {})
        else:
            self._model = artifact
            self._metadata = {}

        if not hasattr(self._model, "predict"):
            raise ModelLoadError("Loaded artifact does not expose a predict method")

    def predict(self, text: str) -> Prediction:
        if self._model is None:
            self.load()

        try:
            label = str(self._model.predict([text])[0])
            scores = self._predict_scores(text)
        except Exception as exc:  # pragma: no cover - defensive boundary around sklearn
            raise ModelLoadError("Model prediction failed") from exc

        confidence = scores.get(label, 1.0)
        return Prediction(category=label, confidence=float(confidence), scores=scores)

    def _predict_scores(self, text: str) -> dict[str, float]:
        if self._model is None:
            raise ModelLoadError("Model is not loaded")

        if hasattr(self._model, "predict_proba"):
            probabilities = self._model.predict_proba([text])[0]
            classes = [str(value) for value in self._model.classes_]
            return {
                category: round(float(probability), 6)
                for category, probability in zip(classes, probabilities, strict=True)
            }

        predicted_label = str(self._model.predict([text])[0])
        return {predicted_label: 1.0}

