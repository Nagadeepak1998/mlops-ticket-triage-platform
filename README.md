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
    E --> G[/health]
    E --> H[/metrics]
    H --> I[Prometheus scrape]
    E --> J[Docker image]
    J --> K[Docker Compose]
    J --> L[Kubernetes]
    J --> M[AWS ECS via Terraform skeleton]
    N[GitHub Actions] --> B
    N --> O[pytest and ruff]
    N --> J
```

## Technical Architecture

- **Data:** deterministic synthetic support tickets in `data/generated/`
- **Model:** scikit-learn `TfidfVectorizer` plus logistic regression
- **Artifact:** joblib bundle with model and metadata in `models/`
- **API:** FastAPI service with typed request/response schemas
- **Observability:** Prometheus-compatible `/metrics`, health checks, structured logs
- **Automation:** Makefile, pytest, ruff, GitHub Actions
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

The GitHub Actions workflow in `.github/workflows/ci.yml` runs:

1. dependency installation
2. `ruff check`
3. `pytest`
4. model training
5. Docker image build

This validates that the code, tests, training pipeline, and container build stay healthy
on every pull request and push to `main`.

## Monitoring

The API exposes Prometheus-compatible metrics at `/metrics`, including:

- `http_requests_total`
- `http_request_latency_seconds`
- `model_predictions_total`
- `model_load_failures_total`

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
- Add MLflow or another model registry for artifact promotion and rollback.
- Add drift monitoring for class distribution and confidence changes.
- Add authentication, authorization, and rate limiting.
- Add a Grafana dashboard and alert rules.
- Add blue/green or canary deployment.
- Add batch inference for historical tickets.
- Add semantic embeddings or transformer-based models after baseline validation.

