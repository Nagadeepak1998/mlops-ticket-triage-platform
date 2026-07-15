"""Batch routing review for unlabeled ticket queues."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from app.model_loader import TicketClassifier
from ml.data import CATEGORIES


@dataclass(frozen=True)
class TicketRoute:
    queue: str
    owner: str
    sla_hours: int


@dataclass(frozen=True)
class RoutingPolicy:
    min_auto_route_confidence: float = 0.62
    priority_review_confidence: float = 0.78
    urgent_priorities: tuple[str, ...] = ("critical", "high")
    urgent_keywords: tuple[str, ...] = ("urgent", "outage", "blocked", "down", "failed")


@dataclass(frozen=True)
class TicketForRouting:
    ticket_id: str
    text: str
    priority: str = "normal"
    customer_tier: str = "standard"


@dataclass(frozen=True)
class RoutedTicket:
    ticket_id: str
    predicted_category: str
    confidence: float
    queue: str
    owner: str
    sla_hours: int
    decision: str
    reason: str
    priority: str
    customer_tier: str


@dataclass(frozen=True)
class RoutingReviewReport:
    status: str
    reviewed_tickets: int
    auto_routed_tickets: int
    human_review_tickets: int
    priority_review_tickets: int
    queue_counts: dict[str, int]
    category_counts: dict[str, int]
    routed_tickets: list[RoutedTicket]
    findings: list[str]
    policy: RoutingPolicy


DEFAULT_ROUTES: dict[str, TicketRoute] = {
    "billing": TicketRoute("billing-ops", "Revenue Support", 24),
    "technical_issue": TicketRoute("technical-support", "Support Engineering", 8),
    "account_access": TicketRoute("identity-access", "Account Operations", 4),
    "feature_request": TicketRoute("product-feedback", "Product Operations", 72),
    "other": TicketRoute("general-support", "Tier 1 Support", 48),
}


def load_manifest(path: Path | str) -> tuple[list[TicketForRouting], RoutingPolicy]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    tickets = [
        TicketForRouting(
            ticket_id=str(item["ticket_id"]),
            text=str(item["text"]),
            priority=str(item.get("priority", "normal")).lower(),
            customer_tier=str(item.get("customer_tier", "standard")).lower(),
        )
        for item in payload["tickets"]
    ]
    policy = RoutingPolicy(**payload.get("policy", {}))
    return tickets, policy


def review_ticket_routing(
    classifier: TicketClassifier,
    tickets: list[TicketForRouting],
    policy: RoutingPolicy | None = None,
) -> RoutingReviewReport:
    if not tickets:
        raise ValueError("routing review requires at least one ticket")

    policy = policy or RoutingPolicy()
    routed_tickets: list[RoutedTicket] = []
    findings: list[str] = []

    for ticket in tickets:
        prediction = classifier.predict(ticket.text)
        if prediction.category not in CATEGORIES:
            raise ValueError(f"unknown predicted category: {prediction.category}")

        route = DEFAULT_ROUTES[prediction.category]
        decision, reason = _decide_route(ticket, prediction.confidence, policy)
        routed_tickets.append(
            RoutedTicket(
                ticket_id=ticket.ticket_id,
                predicted_category=prediction.category,
                confidence=prediction.confidence,
                queue=route.queue,
                owner=route.owner,
                sla_hours=route.sla_hours,
                decision=decision,
                reason=reason,
                priority=ticket.priority,
                customer_tier=ticket.customer_tier,
            )
        )

    queue_counts = Counter(item.queue for item in routed_tickets)
    category_counts = Counter(item.predicted_category for item in routed_tickets)
    auto_routed_tickets = sum(1 for item in routed_tickets if item.decision == "auto_route")
    human_review_tickets = sum(1 for item in routed_tickets if item.decision == "human_review")
    priority_review_tickets = sum(
        1 for item in routed_tickets if item.decision == "priority_review"
    )

    if human_review_tickets:
        findings.append(f"{human_review_tickets} ticket(s) need human review for low confidence")
    if priority_review_tickets:
        findings.append(f"{priority_review_tickets} urgent ticket(s) need priority review")

    status = "ready" if not findings else "review"
    return RoutingReviewReport(
        status=status,
        reviewed_tickets=len(routed_tickets),
        auto_routed_tickets=auto_routed_tickets,
        human_review_tickets=human_review_tickets,
        priority_review_tickets=priority_review_tickets,
        queue_counts=dict(sorted(queue_counts.items())),
        category_counts=dict(sorted(category_counts.items())),
        routed_tickets=routed_tickets,
        findings=findings,
        policy=policy,
    )


def _decide_route(
    ticket: TicketForRouting,
    confidence: float,
    policy: RoutingPolicy,
) -> tuple[str, str]:
    if confidence < policy.min_auto_route_confidence:
        return "human_review", "model confidence is below the auto-route threshold"

    text = ticket.text.lower()
    is_urgent = ticket.priority in policy.urgent_priorities or any(
        keyword in text for keyword in policy.urgent_keywords
    )
    if is_urgent and confidence < policy.priority_review_confidence:
        return "priority_review", "urgent ticket should be reviewed before routing"

    return "auto_route", "confidence and priority policy allow automatic routing"


def render_markdown(report: RoutingReviewReport) -> str:
    findings = "\n".join(f"- {finding}" for finding in report.findings) or "- None"
    queue_rows = "\n".join(
        f"| {queue} | {count} |" for queue, count in report.queue_counts.items()
    )
    category_rows = "\n".join(
        f"| {category} | {count} |" for category, count in report.category_counts.items()
    )
    routed_rows = "\n".join(
        "| "
        f"{item.ticket_id} | {item.predicted_category} | {item.confidence:.3f} | "
        f"{item.queue} | {item.owner} | {item.sla_hours} | {item.decision} | {item.reason} |"
        for item in report.routed_tickets
    )
    return f"""# Ticket Routing Review

## Decision

`{report.status.upper()}`

## Summary

| Metric | Value |
| --- | ---: |
| Reviewed tickets | {report.reviewed_tickets} |
| Auto-routed tickets | {report.auto_routed_tickets} |
| Human review tickets | {report.human_review_tickets} |
| Priority review tickets | {report.priority_review_tickets} |

## Queue Counts

| Queue | Tickets |
| --- | ---: |
{queue_rows}

## Category Counts

| Category | Tickets |
| --- | ---: |
{category_rows}

## Routed Tickets

| Ticket | Category | Confidence | Queue | Owner | SLA hours | Decision | Reason |
| --- | --- | ---: | --- | --- | ---: | --- | --- |
{routed_rows}

## Findings

{findings}

## Policy

| Setting | Value |
| --- | ---: |
| Minimum auto-route confidence | {report.policy.min_auto_route_confidence:.3f} |
| Priority review confidence | {report.policy.priority_review_confidence:.3f} |
"""


def write_report(
    report: RoutingReviewReport,
    json_path: Path | str,
    markdown_path: Path | str,
) -> None:
    json_output = Path(json_path)
    markdown_output = Path(markdown_path)
    json_output.parent.mkdir(parents=True, exist_ok=True)
    markdown_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(asdict(report), indent=2, sort_keys=True), encoding="utf-8")
    markdown_output.write_text(render_markdown(report), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Review batch ticket routing decisions")
    parser.add_argument("--model-path", default="models/ticket_classifier.joblib")
    parser.add_argument("--manifest", default="samples/routing_review_manifest.json")
    parser.add_argument("--json-output", default="reports/routing_review_report.json")
    parser.add_argument("--markdown-output", default="reports/routing_review_report.md")
    parser.add_argument("--fail-on-review", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    tickets, policy = load_manifest(args.manifest)
    classifier = TicketClassifier(args.model_path)
    classifier.load()
    report = review_ticket_routing(classifier, tickets, policy)
    write_report(report, args.json_output, args.markdown_output)
    print(
        f"{report.status.upper()}: reviewed={report.reviewed_tickets} "
        f"auto_route={report.auto_routed_tickets} "
        f"human_review={report.human_review_tickets} "
        f"priority_review={report.priority_review_tickets}"
    )
    if report.findings:
        for finding in report.findings:
            print(f"- {finding}")
    return 2 if args.fail_on_review and report.status == "review" else 0


if __name__ == "__main__":
    sys.exit(main())
