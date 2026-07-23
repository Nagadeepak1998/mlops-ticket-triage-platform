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


class TicketRoutingRequest(BaseModel):
    ticket_id: str = Field(..., min_length=1, max_length=100)
    text: str = Field(..., min_length=settings.min_text_length, max_length=5000)
    priority: str = Field("normal", min_length=1, max_length=50)
    customer_tier: str = Field("standard", min_length=1, max_length=50)

    @field_validator("text", "priority", "customer_tier")
    @classmethod
    def values_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("value must not be blank")
        return cleaned


class RoutingPolicyRequest(BaseModel):
    min_auto_route_confidence: float = Field(0.62, ge=0.0, le=1.0)
    priority_review_confidence: float = Field(0.78, ge=0.0, le=1.0)
    urgent_priorities: tuple[str, ...] = ("critical", "high")
    urgent_keywords: tuple[str, ...] = ("urgent", "outage", "blocked", "down", "failed")


class RoutingReviewRequest(BaseModel):
    tickets: list[TicketRoutingRequest] = Field(..., min_length=1)
    policy: RoutingPolicyRequest = Field(default_factory=RoutingPolicyRequest)


class RoutedTicketResponse(BaseModel):
    ticket_id: str
    predicted_category: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    queue: str
    owner: str
    sla_hours: int
    decision: str
    reason: str
    priority: str
    customer_tier: str


class RoutingReviewResponse(BaseModel):
    status: str
    reviewed_tickets: int
    auto_routed_tickets: int
    human_review_tickets: int
    priority_review_tickets: int
    queue_counts: dict[str, int]
    category_counts: dict[str, int]
    routed_tickets: list[RoutedTicketResponse]
    findings: list[str]


class PromotionEvidenceRequest(BaseModel):
    model_version: str = Field(..., min_length=1)
    model_sha256: str = Field(..., min_length=64, max_length=64)
    dataset_sha256: str = Field(..., min_length=64, max_length=64)
    metrics_sha256: str = Field(..., min_length=64, max_length=64)
    quality_report_sha256: str = Field(..., min_length=64, max_length=64)
    source_commit: str = Field(..., min_length=40, max_length=40)
    quality_status: str
    trained_by: str = Field(..., min_length=1)
    approved_by: str = Field(..., min_length=1)
    approval_ticket: str = Field(..., min_length=1)
    approved_at: str
    target_environment: str


class ArtifactPromotionRequest(BaseModel):
    evidence: PromotionEvidenceRequest
    reference_time: str


class ArtifactPromotionResponse(BaseModel):
    status: str
    promotion_id: str
    evidence_fingerprint: str
    model_version: str
    source_commit: str
    target_environment: str
    findings: list[str]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    model_version: str | None = None


class ErrorResponse(BaseModel):
    error: dict[str, object]
