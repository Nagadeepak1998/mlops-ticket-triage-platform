from pathlib import Path

from app.model_loader import TicketClassifier
from ml.data import generate_synthetic_tickets
from ml.preprocess import prepare_features
from ml.routing_review import (
    RoutingPolicy,
    TicketForRouting,
    load_manifest,
    review_ticket_routing,
    write_report,
)
from ml.train import evaluate_model, save_model, train_text_classifier


def _classifier(path: Path) -> TicketClassifier:
    df = generate_synthetic_tickets(rows_per_class=8, seed=41)
    texts, labels = prepare_features(df)
    model = train_text_classifier(texts, labels)
    metrics = evaluate_model(model, texts, labels)
    save_model(model, path, metrics)
    classifier = TicketClassifier(path)
    classifier.load()
    return classifier


def test_routing_review_assigns_queues_and_decisions(tmp_path: Path) -> None:
    classifier = _classifier(tmp_path / "ticket_classifier.joblib")

    report = review_ticket_routing(
        classifier,
        [
            TicketForRouting(
                ticket_id="SUP-1",
                text="I was charged twice for this month's subscription invoice.",
            ),
            TicketForRouting(
                ticket_id="SUP-2",
                text="Urgent: the API is timing out and our dashboard is down.",
                priority="high",
                customer_tier="enterprise",
            ),
        ],
        RoutingPolicy(min_auto_route_confidence=0.0, priority_review_confidence=1.0),
    )

    assert report.reviewed_tickets == 2
    assert report.status == "review"
    assert report.priority_review_tickets == 1
    assert {item.queue for item in report.routed_tickets}
    assert report.findings == ["1 urgent ticket(s) need priority review"]


def test_routing_review_flags_low_confidence(tmp_path: Path) -> None:
    classifier = _classifier(tmp_path / "ticket_classifier.joblib")

    report = review_ticket_routing(
        classifier,
        [TicketForRouting(ticket_id="SUP-3", text="I have a general documentation question.")],
        RoutingPolicy(min_auto_route_confidence=1.0),
    )

    assert report.status == "review"
    assert report.human_review_tickets == 1
    assert report.routed_tickets[0].decision == "human_review"


def test_routing_review_writes_reports(tmp_path: Path) -> None:
    classifier = _classifier(tmp_path / "ticket_classifier.joblib")
    report = review_ticket_routing(
        classifier,
        [TicketForRouting(ticket_id="SUP-4", text="Please add PDF export for analytics reports.")],
        RoutingPolicy(min_auto_route_confidence=0.0),
    )

    json_path = tmp_path / "routing.json"
    markdown_path = tmp_path / "routing.md"
    write_report(report, json_path, markdown_path)

    assert '"reviewed_tickets": 1' in json_path.read_text(encoding="utf-8")
    assert "# Ticket Routing Review" in markdown_path.read_text(encoding="utf-8")


def test_load_manifest_reads_ticket_policy() -> None:
    tickets, policy = load_manifest("samples/routing_review_manifest.json")

    assert len(tickets) == 5
    assert tickets[0].ticket_id == "SUP-1001"
    assert policy.min_auto_route_confidence == 0.62
