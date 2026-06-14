"""Pydantic schemas for API requests and responses."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from app.config import settings


class TicketPredictionRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=settings.min_text_length,
        max_length=5000,
        examples=["I cannot log into my account after resetting my password"],
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < settings.min_text_length:
            raise ValueError(f"text must contain at least {settings.min_text_length} characters")
        return cleaned


class PredictionResponse(BaseModel):
    category: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    model_version: str
    scores: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    model_version: str | None = None


class ErrorResponse(BaseModel):
    error: dict[str, object]

