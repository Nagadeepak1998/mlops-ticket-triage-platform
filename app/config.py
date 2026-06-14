"""Environment-driven application configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _bool_env(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "mlops-ticket-triage-platform")
    model_path: Path = Path(os.getenv("MODEL_PATH", "models/ticket_classifier.joblib"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_prediction_text: bool = _bool_env("LOG_PREDICTION_TEXT", False)
    min_text_length: int = int(os.getenv("MIN_TEXT_LENGTH", "10"))


settings = Settings()

