# Case Study: MLOps Ticket Triage Platform

## Problem

Support teams receive high volumes of tickets that need fast routing to the right queue.
Manual triage slows response time, creates inconsistent routing, and makes it harder to
measure operational load by category. This project builds a production-shaped ML service
that classifies tickets into `billing`, `technical_issue`, `account_access`,
`feature_request`, and `other`.

## Constraints

- The project must run locally without cloud credentials.
- The first model should be easy to train, inspect, test, and package.
- No user secrets or raw sensitive ticket text should be logged by default.
- Deployment assets should be realistic while staying provider-neutral enough to adapt.
- The repository should show DevOps, MLOps, and AI/ML engineering skills in one workflow.

## Architecture Choices

- **FastAPI** provides a typed HTTP inference service with validation and OpenAPI docs.
- **scikit-learn** keeps the first model lightweight and reproducible.
- **Synthetic data generation** makes the project self-contained for demos and tests.
- **joblib artifacts** package the trained pipeline plus metadata.
- **Prometheus metrics** expose request counts, latency, load failures, and prediction counts.
- **A model quality gate** evaluates labeled tickets before release and produces a Markdown
  readiness report that reviewers can inspect without rerunning the service.
- **A routing review gate** scores unlabeled tickets, maps them to owner queues and SLA
  targets, and keeps low-confidence or urgent cases under human review.
- **An artifact promotion gate** hashes the model, dataset, training metrics, and quality
  report; binds them to the source commit and target environment; and requires a fresh,
  independent approval with a change ticket.
- **Docker and Docker Compose** make the service portable for local and CI runs.
- **Kubernetes manifests** define deployment, service discovery, probes, resources, and HPA.
- **Terraform AWS ECS skeleton** shows how container infrastructure can be provisioned.
- **A GitHub Actions template** documents lint, test, training, and quality-gate validation.

## Tradeoffs

- A TF-IDF plus logistic regression model is not state of the art, but it is explainable,
  fast to train, and appropriate for a first production baseline.
- The dataset is synthetic, so model accuracy is useful for pipeline validation, not proof
  of real-world performance.
- The Docker image can include the trained model artifact for simple deployment. A mature
  system would promote model artifacts through a registry or object store.
- The Terraform skeleton uses ECS Fargate without an ALB to keep the example concise.
  Production traffic should terminate TLS at a load balancer or API gateway.

## Failure Modes

- Missing model artifact: `/health` reports `degraded` and `/predict` returns HTTP 503.
- Invalid input: FastAPI validation returns a structured 422 response.
- Quality regression: `make quality-gate` exits non-zero when accuracy, macro F1,
  per-category recall, or confidence thresholds are missed.
- Routing risk: `make routing-review` flags low-confidence and urgent tickets before
  automatic queue assignment.
- Promotion risk: `make artifact-promotion` blocks failed quality evidence, malformed
  digests, stale or future approvals, same-person training and approval, and unsupported
  target environments.
- Model drift: predictions may become less reliable as ticket language changes.
- Class imbalance: a real dataset may overrepresent common ticket types and underperform
  on rare categories.
- Logging risk: raw ticket text is intentionally disabled by default.
- Infrastructure risk: public ECS tasks are acceptable for a skeleton, but production
  should use private networking, load balancing, and restricted ingress.

## Production-Readiness Checklist

- [x] Deterministic data generation
- [x] Reproducible training command
- [x] Saved model artifact with metadata
- [x] API input validation
- [x] Health and metrics endpoints
- [x] Request latency and count metrics
- [x] Prediction count by class
- [x] CLI and API quality gate for labeled-ticket release readiness
- [x] Tracked Markdown quality report in `reports/quality_gate_report.md`
- [x] CLI and API routing review for queue, owner, SLA, and human-review decisions
- [x] Tracked Markdown routing report in `reports/routing_review_report.md`
- [x] CLI and API artifact promotion review with immutable evidence fingerprints
- [x] Tracked Markdown promotion record in `reports/artifact_promotion_report.md`
- [x] Tests for data, training, model loading, and API behavior
- [x] Dockerfile and Docker Compose
- [x] GitHub Actions CI template
- [x] Kubernetes deployment, service, config, and HPA manifests
- [x] Terraform infrastructure skeleton
- [x] Documentation for local and deployment workflows
- [ ] Real labeled support ticket dataset
- [ ] External model registry integration and automated rollback
- [ ] Canary deployment strategy
- [ ] Data drift and model quality dashboards
- [ ] Authentication and rate limiting for the API

## What I Would Improve Next

1. Replace synthetic data with a labeled, privacy-reviewed ticket dataset.
2. Connect the promotion contract to MLflow or another registry for versioning and rollback.
3. Add data validation with schema checks before training.
4. Add a batch inference job for historical ticket backfills.
5. Add a Prometheus/Grafana dashboard and alert rules.
6. Add CI security checks such as dependency scanning and container image scanning.
7. Deploy behind an ALB or API gateway with TLS, auth, and rate limits.
8. Extend the quality gate into drift and class-distribution dashboards.
