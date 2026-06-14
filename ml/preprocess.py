"""Preprocessing helpers for ticket text."""

from __future__ import annotations

import re

import pandas as pd


def clean_text(text: str) -> str:
    normalized = text.strip().lower()
    return re.sub(r"\s+", " ", normalized)


def prepare_features(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    required_columns = {"text", "category"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    clean_tickets = [clean_text(str(value)) for value in df["text"].tolist()]
    labels = [str(value) for value in df["category"].tolist()]
    return clean_tickets, labels

