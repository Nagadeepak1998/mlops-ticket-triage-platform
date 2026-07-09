"""Model quality gate for labeled ticket triage evaluation sets."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from sklearn.metrics import f1_score

from app.model_loader import TicketClassifier
from ml.data import CATEGORIES


@dataclass(frozen=True)
class LabeledTicket:
    text: str
    expected_category: str


@dataclass(frozen=True)
class QualityThresholds:
    min_accuracy: float = 0.85
    min_macro_f1: float = 0.85
    min_category_recall: float = 0.70
    min_confidence: float = 0.50
    max_low_confidence_rate: float = 0.25


@dataclass(frozen=True)
class QualityGateReport:
    status: str
    accuracy: float
    macro_f1: float
    reviewed_tickets: int
    failed_tickets: int
    low_confidence_tickets: int
    low_confidence_rate: float
    category_recall: dict[str, float]
    findings: list[str]
    thresholds: QualityThresholds


def load_manifest(path: Path | str) -> tuple[list[LabeledTicket], QualityThresholds]:
    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    examples = [
        LabeledTicket(text=str(item["text"]), expected_category=str(item["expected_category"]))
        for item in payload["examples"]
    ]
    thresholds = QualityThresholds(**payload.get("thresholds", {}))
    return examples, thresholds


def evaluate_quality_gate(
    classifier: TicketClassifier,
    examples: list[LabeledTicket],
    thresholds: QualityThresholds | None = None,
) -> QualityGateReport:
    if not examples:
        raise ValueError("quality gate requires at least one labeled ticket")

    thresholds = thresholds or QualityThresholds()
    expected: list[str] = []
    predicted: list[str] = []
    low_confidence_tickets = 0
    category_totals: Counter[str] = Counter()
    category_correct: Counter[str] = Counter()

    for example in examples:
        if example.expected_category not in CATEGORIES:
            raise ValueError(f"unknown expected category: {example.expected_category}")

        prediction = classifier.predict(example.text)
        expected.append(example.expected_category)
        predicted.append(prediction.category)
        category_totals[example.expected_category] += 1
        if prediction.category == example.expected_category:
            category_correct[example.expected_category] += 1
        if prediction.confidence < thresholds.min_confidence:
            low_confidence_tickets += 1

    failed_tickets = sum(
        1 for actual, forecast in zip(expected, predicted, strict=True) if actual != forecast
    )
    reviewed_tickets = len(examples)
    accuracy = round((reviewed_tickets - failed_tickets) / reviewed_tickets, 6)
    macro_f1 = round(
        float(
            f1_score(
                expected,
                predicted,
                labels=list(CATEGORIES),
                average="macro",
                zero_division=0,
            )
        ),
        6,
    )
    low_confidence_rate = round(low_confidence_tickets / reviewed_tickets, 6)
    category_recall = {
        category: round(category_correct[category] / total, 6)
        for category, total in sorted(category_totals.items())
    }

    findings = _build_findings(
        accuracy=accuracy,
        macro_f1=macro_f1,
        low_confidence_rate=low_confidence_rate,
        category_recall=category_recall,
        thresholds=thresholds,
    )
    status = "pass" if not findings else "block"

    return QualityGateReport(
        status=status,
        accuracy=accuracy,
        macro_f1=macro_f1,
        reviewed_tickets=reviewed_tickets,
        failed_tickets=failed_tickets,
        low_confidence_tickets=low_confidence_tickets,
        low_confidence_rate=low_confidence_rate,
        category_recall=category_recall,
        findings=findings,
        thresholds=thresholds,
    )


def _build_findings(
    *,
    accuracy: float,
    macro_f1: float,
    low_confidence_rate: float,
    category_recall: dict[str, float],
    thresholds: QualityThresholds,
) -> list[str]:
    findings: list[str] = []
    if accuracy < thresholds.min_accuracy:
        findings.append(f"accuracy {accuracy:.3f} is below threshold {thresholds.min_accuracy:.3f}")
    if macro_f1 < thresholds.min_macro_f1:
        findings.append(f"macro_f1 {macro_f1:.3f} is below threshold {thresholds.min_macro_f1:.3f}")
    if low_confidence_rate > thresholds.max_low_confidence_rate:
        findings.append(
            "low confidence rate "
            f"{low_confidence_rate:.3f} exceeds threshold {thresholds.max_low_confidence_rate:.3f}"
        )
    for category, recall in category_recall.items():
        if recall < thresholds.min_category_recall:
            findings.append(
                f"{category} recall {recall:.3f} is below threshold "
                f"{thresholds.min_category_recall:.3f}"
            )
    return findings


def render_markdown(report: QualityGateReport) -> str:
    findings = "\n".join(f"- {finding}" for finding in report.findings) or "- None"
    recall_rows = "\n".join(
        f"| {category} | {recall:.3f} |" for category, recall in report.category_recall.items()
    )
    return f"""# Ticket Triage Model Quality Gate

## Decision

`{report.status.upper()}`

## Summary

| Metric | Value |
| --- | ---: |
| Reviewed tickets | {report.reviewed_tickets} |
| Failed tickets | {report.failed_tickets} |
| Accuracy | {report.accuracy:.3f} |
| Macro F1 | {report.macro_f1:.3f} |
| Low confidence tickets | {report.low_confidence_tickets} |
| Low confidence rate | {report.low_confidence_rate:.3f} |

## Category Recall

| Category | Recall |
| --- | ---: |
{recall_rows}

## Findings

{findings}

## Thresholds

| Threshold | Value |
| --- | ---: |
| Minimum accuracy | {report.thresholds.min_accuracy:.3f} |
| Minimum macro F1 | {report.thresholds.min_macro_f1:.3f} |
| Minimum category recall | {report.thresholds.min_category_recall:.3f} |
| Minimum confidence | {report.thresholds.min_confidence:.3f} |
| Maximum low confidence rate | {report.thresholds.max_low_confidence_rate:.3f} |
"""


def write_report(
    report: QualityGateReport,
    json_path: Path | str,
    markdown_path: Path | str,
) -> None:
    json_output = Path(json_path)
    markdown_output = Path(markdown_path)
    json_output.parent.mkdir(parents=True, exist_ok=True)
    markdown_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(
        json.dumps(asdict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    markdown_output.write_text(render_markdown(report), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a labeled ticket triage quality gate")
    parser.add_argument("--model-path", default="models/ticket_classifier.joblib")
    parser.add_argument("--manifest", default="samples/quality_gate_manifest.json")
    parser.add_argument("--json-output", default="reports/quality_gate_report.json")
    parser.add_argument("--markdown-output", default="reports/quality_gate_report.md")
    parser.add_argument("--fail-on-block", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    examples, thresholds = load_manifest(args.manifest)
    classifier = TicketClassifier(args.model_path)
    classifier.load()
    report = evaluate_quality_gate(classifier, examples, thresholds)
    write_report(report, args.json_output, args.markdown_output)
    print(
        f"{report.status.upper()}: accuracy={report.accuracy:.3f} "
        f"macro_f1={report.macro_f1:.3f} "
        f"failed={report.failed_tickets}/{report.reviewed_tickets}"
    )
    if report.findings:
        for finding in report.findings:
            print(f"- {finding}")
    return 2 if args.fail_on_block and report.status == "block" else 0


if __name__ == "__main__":
    sys.exit(main())
