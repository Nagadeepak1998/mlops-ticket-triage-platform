from dataclasses import replace
from datetime import UTC, datetime

from ml.artifact_promotion import PromotionEvidence, evaluate_promotion, render_markdown


def _evidence() -> PromotionEvidence:
    return PromotionEvidence(
        model_version="20260723150000",
        model_sha256="a" * 64,
        dataset_sha256="b" * 64,
        metrics_sha256="c" * 64,
        quality_report_sha256="d" * 64,
        source_commit="e" * 40,
        quality_status="pass",
        trained_by="ml-training-pipeline",
        approved_by="platform-release-manager",
        approval_ticket="CHG-2026-0723",
        approved_at="2026-07-23T15:00:00Z",
        target_environment="staging",
    )


def test_promotion_is_ready_with_complete_independent_evidence() -> None:
    report = evaluate_promotion(
        _evidence(),
        reference_time=datetime(2026, 7, 23, 16, 0, tzinfo=UTC),
    )

    assert report.status == "ready"
    assert not report.findings
    assert len(report.promotion_id) == 64
    assert "READY" in render_markdown(report)


def test_promotion_blocks_failed_quality_and_same_person_approval() -> None:
    report = evaluate_promotion(
        replace(
            _evidence(),
            quality_status="block",
            approved_by="ml-training-pipeline",
        ),
        reference_time=datetime(2026, 7, 23, 16, 0, tzinfo=UTC),
    )

    assert report.status == "blocked"
    assert "quality gate status is block, not pass" in report.findings
    assert "promotion approval must be independent from model training" in report.findings


def test_promotion_blocks_stale_approval_and_invalid_digest() -> None:
    report = evaluate_promotion(
        replace(
            _evidence(),
            model_sha256="not-a-digest",
            approved_at="2026-07-21T12:00:00Z",
        ),
        reference_time=datetime(2026, 7, 23, 16, 0, tzinfo=UTC),
    )

    assert report.status == "blocked"
    assert any("model_sha256" in finding for finding in report.findings)
    assert any("maximum is 24" in finding for finding in report.findings)
