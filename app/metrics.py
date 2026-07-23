"""Prometheus metrics for the API and model predictions."""

from __future__ import annotations

from prometheus_client import Counter, Histogram

HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total HTTP requests handled by the API.",
    ["method", "endpoint", "status_code"],
)

HTTP_REQUEST_LATENCY_SECONDS = Histogram(
    "http_request_latency_seconds",
    "HTTP request latency in seconds.",
    ["method", "endpoint"],
)

MODEL_PREDICTIONS_TOTAL = Counter(
    "model_predictions_total",
    "Total model predictions by predicted category.",
    ["category"],
)

MODEL_LOAD_FAILURES_TOTAL = Counter(
    "model_load_failures_total",
    "Total model artifact loading failures.",
)

QUALITY_GATE_REVIEWS_TOTAL = Counter(
    "ticket_triage_quality_gate_reviews_total",
    "Total ticket triage quality gate reviews by status.",
    ["status"],
)

ROUTING_REVIEWS_TOTAL = Counter(
    "ticket_triage_routing_reviews_total",
    "Total ticket triage routing reviews by status.",
    ["status"],
)

ARTIFACT_PROMOTION_REVIEWS_TOTAL = Counter(
    "ticket_triage_artifact_promotion_reviews_total",
    "Total model artifact promotion reviews by status and target environment.",
    ["status", "target_environment"],
)
