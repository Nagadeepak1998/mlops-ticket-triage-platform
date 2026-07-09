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


class LabeledTicketRequest(BaseModel):
    text: str = Field(..., min_length=settings.min_text_length, max_length=5000)
    expected_category: str


class QualityThresholdRequest(BaseModel):
    min_accuracy: float = Field(0.85, ge=0.0, le=1.0)
    min_macro_f1: float = Field(0.85, ge=0.0, le=1.0)
    min_category_recall: float = Field(0.70, ge=0.0, le=1.0)
    min_confidence: float = Field(0.50, ge=0.0, le=1.0)
    max_low_confidence_rate: float = Field(0.25, ge=0.0, le=1.0)


class QualityGateRequest(BaseModel):
    examples: list[LabeledTicketRequest] = Field(..., min_length=1)
    thresholds: QualityThresholdRequest = Field(default_factory=QualityThresholdRequest)


class QualityGateResponse(BaseModel):
    status: str
    accuracy: float
    macro_f1: float
    reviewed_tickets: int
    failed_tickets: int
    low_confidence_tickets: int
    low_confidence_rate: float
    category_recall: dict[str, float]
    findings: list[str]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    model_version: str | None = None


class ErrorResponse(BaseModel):
    error: dict[str, object]
