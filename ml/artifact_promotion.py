"""Auditable model artifact promotion gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib

SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class PromotionEvidence:
    model_version: str
    model_sha256: str
    dataset_sha256: str
    metrics_sha256: str
    quality_report_sha256: str
    source_commit: str
    quality_status: str
    trained_by: str
    approved_by: str
    approval_ticket: str
    approved_at: str
    target_environment: str


@dataclass(frozen=True)
class PromotionPolicy:
    allowed_environments: tuple[str, ...] = ("staging", "production")
    max_approval_age_hours: int = 24


@dataclass(frozen=True)
class PromotionReport:
    status: str
    promotion_id: str
    evidence_fingerprint: str
    model_version: str
    source_commit: str
    target_environment: str
    findings: list[str]
    evidence: PromotionEvidence


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_source_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def collect_evidence(manifest: dict[str, object]) -> PromotionEvidence:
    model_path = Path(str(manifest["model_path"]))
    model_bundle = joblib.load(model_path)
    metadata = model_bundle.get("metadata", {})
    quality_path = Path(str(manifest["quality_report_path"]))
    quality_report = json.loads(quality_path.read_text(encoding="utf-8"))

    return PromotionEvidence(
        model_version=str(metadata.get("model_version", "unknown")),
        model_sha256=sha256_file(model_path),
        dataset_sha256=sha256_file(str(manifest["dataset_path"])),
        metrics_sha256=sha256_file(str(manifest["metrics_path"])),
        quality_report_sha256=sha256_file(quality_path),
        source_commit=current_source_commit(),
        quality_status=str(quality_report.get("status", "unknown")),
        trained_by=str(manifest["trained_by"]),
        approved_by=str(manifest["approved_by"]),
        approval_ticket=str(manifest["approval_ticket"]),
        approved_at=str(manifest["approved_at"]),
        target_environment=str(manifest["target_environment"]),
    )


def evaluate_promotion(
    evidence: PromotionEvidence,
    *,
    reference_time: datetime,
    policy: PromotionPolicy | None = None,
) -> PromotionReport:
    policy = policy or PromotionPolicy()
    findings: list[str] = []

    for field_name in (
        "model_sha256",
        "dataset_sha256",
        "metrics_sha256",
        "quality_report_sha256",
    ):
        value = getattr(evidence, field_name)
        if not SHA256_PATTERN.fullmatch(value):
            findings.append(f"{field_name} must be a lowercase SHA-256 digest")
    if not COMMIT_PATTERN.fullmatch(evidence.source_commit):
        findings.append("source_commit must be a full lowercase Git SHA")
    if evidence.quality_status != "pass":
        findings.append(f"quality gate status is {evidence.quality_status}, not pass")
    if evidence.trained_by == evidence.approved_by:
        findings.append("promotion approval must be independent from model training")
    if not evidence.approval_ticket.strip():
        findings.append("approval_ticket is required")
    if evidence.target_environment not in policy.allowed_environments:
        findings.append(
            f"target_environment {evidence.target_environment} is not allowed"
        )

    try:
        approved_at = datetime.fromisoformat(evidence.approved_at.replace("Z", "+00:00"))
        if approved_at.tzinfo is None:
            approved_at = approved_at.replace(tzinfo=UTC)
        age_hours = (reference_time - approved_at).total_seconds() / 3600
        if age_hours < 0:
            findings.append("approval timestamp is in the future")
        elif age_hours > policy.max_approval_age_hours:
            findings.append(
                f"approval is {age_hours:.1f} hours old; maximum is "
                f"{policy.max_approval_age_hours}"
            )
    except ValueError:
        findings.append("approved_at must be an ISO-8601 timestamp")

    canonical = json.dumps(asdict(evidence), sort_keys=True, separators=(",", ":"))
    fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
    promotion_id = hashlib.sha256(
        f"{evidence.model_sha256}:{evidence.target_environment}:{evidence.approval_ticket}".encode()
    ).hexdigest()
    return PromotionReport(
        status="ready" if not findings else "blocked",
        promotion_id=promotion_id,
        evidence_fingerprint=fingerprint,
        model_version=evidence.model_version,
        source_commit=evidence.source_commit,
        target_environment=evidence.target_environment,
        findings=findings,
        evidence=evidence,
    )


def render_markdown(report: PromotionReport) -> str:
    findings = "\n".join(f"- {item}" for item in report.findings) or "- None"
    evidence = report.evidence
    return f"""# Model Artifact Promotion Review

## Decision

`{report.status.upper()}`

## Release Identity

| Field | Value |
| --- | --- |
| Promotion ID | `{report.promotion_id}` |
| Evidence fingerprint | `{report.evidence_fingerprint}` |
| Model version | `{report.model_version}` |
| Source commit | `{report.source_commit}` |
| Target environment | `{report.target_environment}` |
| Approval ticket | `{evidence.approval_ticket}` |

## Immutable Evidence

| Artifact | SHA-256 |
| --- | --- |
| Model | `{evidence.model_sha256}` |
| Dataset | `{evidence.dataset_sha256}` |
| Training metrics | `{evidence.metrics_sha256}` |
| Quality report | `{evidence.quality_report_sha256}` |

## Governance

| Check | Value |
| --- | --- |
| Quality gate | `{evidence.quality_status}` |
| Trained by | `{evidence.trained_by}` |
| Approved by | `{evidence.approved_by}` |
| Approved at | `{evidence.approved_at}` |

## Findings

{findings}
"""


def write_report(report: PromotionReport, json_path: Path | str, markdown_path: Path | str) -> None:
    json_output = Path(json_path)
    markdown_output = Path(markdown_path)
    json_output.parent.mkdir(parents=True, exist_ok=True)
    markdown_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(asdict(report), indent=2, sort_keys=True), encoding="utf-8")
    markdown_output.write_text(render_markdown(report), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Review a model artifact promotion")
    parser.add_argument("--manifest", default="samples/artifact_promotion_manifest.json")
    parser.add_argument("--reference-time", required=True)
    parser.add_argument("--json-output", default="reports/artifact_promotion_report.json")
    parser.add_argument("--markdown-output", default="reports/artifact_promotion_report.md")
    parser.add_argument("--fail-on-block", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    evidence = collect_evidence(manifest)
    reference_time = datetime.fromisoformat(args.reference_time.replace("Z", "+00:00"))
    report = evaluate_promotion(evidence, reference_time=reference_time)
    write_report(report, args.json_output, args.markdown_output)
    print(
        f"{report.status.upper()}: model={report.model_version} "
        f"target={report.target_environment} promotion_id={report.promotion_id}"
    )
    for finding in report.findings:
        print(f"- {finding}")
    return 2 if args.fail_on_block and report.status == "blocked" else 0


if __name__ == "__main__":
    sys.exit(main())
