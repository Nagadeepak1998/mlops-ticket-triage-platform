# mlops-ticket-triage-platform

Production-shaped MLOps project for classifying support tickets into `billing`,
`technical_issue`, `account_access`, `feature_request`, and `other`.

The project demonstrates a full AI/ML service workflow: synthetic data generation,
training, evaluation, model artifact packaging, FastAPI inference, tests, Docker,
CI/CD, Kubernetes manifests, Terraform infrastructure skeleton, and Prometheus metrics.

## Business Problem

Support teams need to route incoming tickets quickly and consistently. A ticket triage
classifier can reduce manual queue assignment, expose category-level workload trends,
and create a foundation for automated support operations.

## Architecture

```mermaid
flowchart LR
    A[Synthetic ticket generator] --> B[Training pipeline]
    B --> C[Model artifact: joblib]
    B --> D[Metrics report: JSON]
    C --> E[FastAPI inference service]
    E --> F[/predict]
    E --> G[/quality/evaluate]
    E --> H[/routing/review]
    E --> I[/artifacts/promotion-review]
    E --> J[/health]
    E --> X[/metrics]
    C --> K[Quality gate CLI]
    K --> L[Markdown readiness report]
    C --> M[Routing review CLI]
    M --> N[Queue/SLA report]
    C --> O[Artifact promotion CLI]
    O --> P[Immutable promotion record]
    X --> Q[Prometheus scrape]
    E --> R[Docker image]
    R --> S[Docker Compose]
    R --> T[Kubernetes]
    R --> U[AWS ECS via Terraform skeleton]
    V[GitHub Actions template] --> B
    V --> W[pytest and ruff]
    V --> R
```

## Technical Architecture

- **Data:** deterministic synthetic support tickets in `data/generated/`
- **Model:** scikit-learn `TfidfVectorizer` plus logistic regression
- **Artifact:** joblib bundle with model and metadata in `models/`
- **API:** FastAPI service with typed request/response schemas
- **Quality gates:** labeled-ticket evaluation through CLI and `POST /quality/evaluate`
- **Routing review:** batch queue/SLA assignment through CLI and `POST /routing/review`
- **Artifact promotion:** immutable model/data/metrics/quality digests plus independent
  approval checks through CLI and `POST /artifacts/promotion-review`
- **Observability:** Prometheus-compatible `/metrics`, health checks, structured logs
- **Automation:** Makefile, pytest, ruff, GitHub Actions template
- **Packaging:** Dockerfile and Docker Compose
- **Deployment:** Kubernetes manifests and AWS ECS Terraform skeleton

## Local Setup

```bash
make setup
```

This creates `.venv` and installs pinned dependencies from `requirements.txt`.

## Train the Model

```bash
make train
```

Outputs:

- `data/generated/support_tickets.csv`
- `models/ticket_classifier.joblib`
- `reports/training_metrics.json`

## Run Tests

```bash
make test
```

Optional lint:

```bash
make lint
```

## Run the Model Quality Gate

The repo includes a deterministic labeled-ticket manifest in
`samples/quality_gate_manifest.json`. The gate trains the model, evaluates the
manifest, writes JSON plus Markdown reports, and exits non-zero when thresholds
are blocked.

```bash
make quality-gate
```

Tracked reviewer artifact:

- `reports/quality_gate_report.md`

API parity is available through `POST /quality/evaluate` for online release
checks against the loaded model.

## Run the Ticket Routing Review

The repo includes a deterministic unlabeled-ticket manifest in
`samples/routing_review_manifest.json`. The review scores each ticket, assigns the
operational queue and owner, applies confidence and priority rules, and writes JSON
plus Markdown reports.

```bash
make routing-review
```

Tracked reviewer artifact:

- `reports/routing_review_report.md`

API parity is available through `POST /routing/review` for online batch routing checks.
The endpoint is useful for pre-routing review queues where low-confidence or urgent
tickets should stay under human control.

## Review a Model Artifact Promotion

The promotion gate binds the model, training dataset, metrics, quality report, source
commit, target environment, change ticket, and independent approval into one
deterministic evidence fingerprint and promotion ID.

```bash
make artifact-promotion
```

Tracked reviewer artifact:

- `reports/artifact_promotion_report.md`

The sample is pinned to an explicit reference time so its approval-age result is
reproducible. API parity is available through `POST /artifacts/promotion-review`;
the Prometheus counter records decisions by status and target environment. This is
an auditable local promotion contract, not a claim that an external registry or
production environment was changed.

## Run the API Locally

Train first so the model artifact exists:

```bash
make train
make run
```

Health check:

```bash
curl http://localhost:8000/health
```

Prediction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"I cannot log into my account after resetting my password"}'
```

Example response:

```json
{
  "category": "account_access",
  "confidence": 0.82,
  "model_version": "20260613183000",
  "scores": {
    "account_access": 0.82,
    "billing": 0.03,
    "feature_request": 0.04,
    "other": 0.05,
    "technical_issue": 0.06
  }
}
```

## Docker Usage

Train the model, then build and run:

```bash
make train
make docker-build
docker run --rm -p 8000:8000 \
  -e MODEL_PATH=/app/models/ticket_classifier.joblib \
  mlops-ticket-triage-platform:local
```

Docker Compose:

```bash
make train
make docker-up
```

## Kubernetes Deployment

Build and push an image that includes the trained model artifact, then update
`infra/k8s/deployment.yaml` with your image:

```bash
kubectl apply -k infra/k8s
kubectl rollout status deployment/ticket-triage-api
kubectl port-forward service/ticket-triage-api 8000:80
```

The deployment includes:

- readiness and liveness probes on `/health`
- Prometheus scrape annotations for `/metrics`
- CPU and memory requests/limits
- non-root container security context
- optional HPA in `infra/k8s/hpa.yaml`

## Terraform Notes

`infra/terraform` contains an AWS ECS Fargate skeleton. It creates an ECR repo,
ECS cluster, task definition, service, CloudWatch logs, IAM execution role, and
security group.

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with your AWS account, VPC, subnet, CIDR, and image URI.
terraform init
terraform plan -out app.tfplan
terraform apply app.tfplan
```

Local development does not require cloud credentials.

## CI/CD

The workflow template in `docs/github-actions/ci.yml` runs:

1. dependency installation
2. `ruff check`
3. `pytest`
4. model training
5. model quality gate

This validates that the code, tests, training pipeline, and model quality gate stay healthy
on every pull request and push to `main` once activated.

To activate it as a real GitHub Actions workflow, copy it to
`.github/workflows/ci.yml` after refreshing the GitHub token with workflow scope:

```bash
gh auth refresh -h github.com -s workflow
```

## Monitoring

The API exposes Prometheus-compatible metrics at `/metrics`, including:

- `http_requests_total`
- `http_request_latency_seconds`
- `model_predictions_total`
- `model_load_failures_total`
- `ticket_triage_quality_gate_reviews_total`
- `ticket_triage_routing_reviews_total`
- `ticket_triage_artifact_promotion_reviews_total`

Prediction logs do not store raw ticket text by default. They include category,
confidence, text length, and a short SHA-256 fingerprint. Set
`LOG_PREDICTION_TEXT=true` only in controlled debugging environments.

## Security and Configuration

- No hardcoded secrets
- Environment-variable configuration via `app/config.py`
- Non-root Docker runtime user
- Kubernetes security context drops Linux capabilities
- Raw prediction text logging disabled by default
- Terraform variables keep cloud-specific values outside source code

## What This Project Demonstrates

**DevOps**

- Docker image design
- Docker Compose local runtime
- GitHub Actions CI/CD
- Kubernetes manifests with probes, resources, and HPA
- Terraform infrastructure skeleton
- Makefile automation

**MLOps**

- Reproducible training pipeline
- Model artifact packaging
- Metrics report generation
- Model loading smoke tests
- Model quality gate for release readiness
- Batch routing review for queue, owner, SLA, and human-review decisions
- Reproducible model, dataset, metrics, and quality-report provenance
- Independent, time-bounded artifact promotion approvals and immutable decision IDs
- Inference service health checks
- Monitoring hooks for runtime and prediction behavior

**AI/ML Engineering**

- Text classification pipeline
- Data generation and preprocessing
- Train/test split and evaluation
- Confidence-like prediction scores
- Clear model limitations and improvement path

## Future Improvements

- Replace synthetic data with labeled, privacy-reviewed real tickets.
- Connect the promotion contract to MLflow or another model registry and rollback workflow.
- Add drift monitoring for class distribution and confidence changes.
- Add authentication, authorization, and rate limiting.
- Add a Grafana dashboard and alert rules.
- Add blue/green or canary deployment.
- Add batch inference for historical tickets.
- Add semantic embeddings or transformer-based models after baseline validation.
