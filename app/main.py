"""FastAPI application entrypoint."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import settings
from app.logging_config import configure_logging, text_fingerprint
from app.metrics import (
    ARTIFACT_PROMOTION_REVIEWS_TOTAL,
    HTTP_REQUEST_LATENCY_SECONDS,
    HTTP_REQUESTS_TOTAL,
    MODEL_LOAD_FAILURES_TOTAL,
    MODEL_PREDICTIONS_TOTAL,
    QUALITY_GATE_REVIEWS_TOTAL,
    ROUTING_REVIEWS_TOTAL,
)
from app.model_loader import ModelLoadError, TicketClassifier
from app.schemas import (
    ArtifactPromotionRequest,
    ArtifactPromotionResponse,
    ErrorResponse,
    HealthResponse,
    PredictionResponse,
    QualityGateRequest,
    QualityGateResponse,
    RoutingReviewRequest,
    RoutingReviewResponse,
    TicketPredictionRequest,
)
from ml.artifact_promotion import PromotionEvidence, evaluate_promotion
from ml.quality_gate import LabeledTicket, QualityThresholds, evaluate_quality_gate
from ml.routing_review import RoutingPolicy, TicketForRouting, review_ticket_routing

configure_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    classifier = TicketClassifier(settings.model_path)
    try:
        classifier.load()
        logger.info("model_loaded path=%s metadata=%s", settings.model_path, classifier.metadata)
    except ModelLoadError as exc:
        MODEL_LOAD_FAILURES_TOTAL.inc()
        logger.warning("model_not_loaded path=%s error=%s", settings.model_path, exc)
    app.state.classifier = classifier
    yield


app = FastAPI(
    title="MLOps Ticket Triage Platform",
    description="Support ticket classification API with training, metrics, and deployment assets.",
    version="0.2.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start_time = time.perf_counter()
    endpoint = request.url.path
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        route = request.scope.get("route")
        if route is not None and getattr(route, "path", None):
            endpoint = route.path
        return response
    finally:
        elapsed = time.perf_counter() - start_time
        HTTP_REQUESTS_TOTAL.labels(
            method=request.method,
            endpoint=endpoint,
            status_code=str(status_code),
        ).inc()
        HTTP_REQUEST_LATENCY_SECONDS.labels(
            method=request.method,
            endpoint=endpoint,
        ).observe(elapsed)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "validation_error",
                "message": "Request validation failed",
                "details": jsonable_encoder(exc.errors()),
            }
        },
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_request: Request, exc: StarletteHTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": "http_error",
                "message": exc.detail,
            }
        },
    )


@app.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    classifier: TicketClassifier = request.app.state.classifier
    metadata = classifier.metadata
    return HealthResponse(
        status="ok" if classifier.is_loaded else "degraded",
        model_loaded=classifier.is_loaded,
        model_path=str(classifier.model_path),
        model_version=metadata.get("model_version"),
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def predict(payload: TicketPredictionRequest, request: Request) -> PredictionResponse:
    classifier: TicketClassifier = request.app.state.classifier
    if not classifier.is_loaded:
        try:
            classifier.load()
        except ModelLoadError as exc:
            MODEL_LOAD_FAILURES_TOTAL.inc()
            raise HTTPException(status_code=503, detail="Model artifact is not available") from exc

    prediction = classifier.predict(payload.text)
    MODEL_PREDICTIONS_TOTAL.labels(category=prediction.category).inc()

    metadata = classifier.metadata
    if settings.log_prediction_text:
        logger.info(
            "prediction_completed category=%s confidence=%.4f text=%r",
            prediction.category,
            prediction.confidence,
            payload.text,
        )
    else:
        logger.info(
            "prediction_completed category=%s confidence=%.4f text_length=%d text_sha256=%s",
            prediction.category,
            prediction.confidence,
            len(payload.text),
            text_fingerprint(payload.text),
        )

    return PredictionResponse(
        category=prediction.category,
        confidence=prediction.confidence,
        model_version=str(metadata.get("model_version", "unknown")),
        scores=prediction.scores,
    )


@app.post(
    "/quality/evaluate",
    response_model=QualityGateResponse,
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def evaluate_quality(payload: QualityGateRequest, request: Request) -> QualityGateResponse:
    classifier: TicketClassifier = request.app.state.classifier
    if not classifier.is_loaded:
        try:
            classifier.load()
        except ModelLoadError as exc:
            MODEL_LOAD_FAILURES_TOTAL.inc()
            raise HTTPException(status_code=503, detail="Model artifact is not available") from exc

    examples = [
        LabeledTicket(text=example.text, expected_category=example.expected_category)
        for example in payload.examples
    ]
    thresholds = QualityThresholds(**payload.thresholds.model_dump())
    try:
        report = evaluate_quality_gate(classifier, examples, thresholds)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    QUALITY_GATE_REVIEWS_TOTAL.labels(status=report.status).inc()
    return QualityGateResponse(
        status=report.status,
        accuracy=report.accuracy,
        macro_f1=report.macro_f1,
        reviewed_tickets=report.reviewed_tickets,
        failed_tickets=report.failed_tickets,
        low_confidence_tickets=report.low_confidence_tickets,
        low_confidence_rate=report.low_confidence_rate,
        category_recall=report.category_recall,
        findings=report.findings,
    )


@app.post(
    "/routing/review",
    response_model=RoutingReviewResponse,
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def review_routing(
    payload: RoutingReviewRequest,
    request: Request,
) -> RoutingReviewResponse:
    classifier: TicketClassifier = request.app.state.classifier
    if not classifier.is_loaded:
        try:
            classifier.load()
        except ModelLoadError as exc:
            MODEL_LOAD_FAILURES_TOTAL.inc()
            raise HTTPException(status_code=503, detail="Model artifact is not available") from exc

    tickets = [
        TicketForRouting(
            ticket_id=item.ticket_id,
            text=item.text,
            priority=item.priority.lower(),
            customer_tier=item.customer_tier.lower(),
        )
        for item in payload.tickets
    ]
    policy = RoutingPolicy(**payload.policy.model_dump())
    try:
        report = review_ticket_routing(classifier, tickets, policy)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    ROUTING_REVIEWS_TOTAL.labels(status=report.status).inc()
    return RoutingReviewResponse(
        status=report.status,
        reviewed_tickets=report.reviewed_tickets,
        auto_routed_tickets=report.auto_routed_tickets,
        human_review_tickets=report.human_review_tickets,
        priority_review_tickets=report.priority_review_tickets,
        queue_counts=report.queue_counts,
        category_counts=report.category_counts,
        routed_tickets=[
            {
                "ticket_id": item.ticket_id,
                "predicted_category": item.predicted_category,
                "confidence": item.confidence,
                "queue": item.queue,
                "owner": item.owner,
                "sla_hours": item.sla_hours,
                "decision": item.decision,
                "reason": item.reason,
                "priority": item.priority,
                "customer_tier": item.customer_tier,
            }
            for item in report.routed_tickets
        ],
        findings=report.findings,
    )


@app.post(
    "/artifacts/promotion-review",
    response_model=ArtifactPromotionResponse,
    responses={422: {"model": ErrorResponse}},
)
async def review_artifact_promotion(
    payload: ArtifactPromotionRequest,
) -> ArtifactPromotionResponse:
    try:
        reference_time = datetime.fromisoformat(
            payload.reference_time.replace("Z", "+00:00")
        )
        report = evaluate_promotion(
            PromotionEvidence(**payload.evidence.model_dump()),
            reference_time=reference_time,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    ARTIFACT_PROMOTION_REVIEWS_TOTAL.labels(
        status=report.status,
        target_environment=report.target_environment,
    ).inc()
    return ArtifactPromotionResponse(
        status=report.status,
        promotion_id=report.promotion_id,
        evidence_fingerprint=report.evidence_fingerprint,
        model_version=report.model_version,
        source_commit=report.source_commit,
        target_environment=report.target_environment,
        findings=report.findings,
    )


@app.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
