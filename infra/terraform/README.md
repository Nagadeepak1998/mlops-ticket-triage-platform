# Terraform Deployment Skeleton

This folder contains an AWS ECS Fargate skeleton for running the ticket triage API.
It creates:

- ECR repository with image scanning
- ECS cluster with container insights
- CloudWatch log group
- ECS task definition and service
- IAM task execution role
- Security group for API traffic

## Prerequisites

- Terraform 1.6+
- AWS CLI authenticated with permissions to create ECS, ECR, IAM, logs, and security groups
- Existing VPC and public subnets
- A built and pushed Docker image that includes `models/ticket_classifier.joblib`

## Example Flow

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with your VPC, subnet, CIDR, region, and image URI.
terraform init
terraform plan -out app.tfplan
terraform apply app.tfplan
```

For a production deployment, add an Application Load Balancer, TLS, private subnets
with NAT, remote state, least-privilege task roles, and a model artifact promotion flow.

