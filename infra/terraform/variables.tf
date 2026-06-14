variable "aws_region" {
  description = "AWS region for the ECS service."
  type        = string
  default     = "us-east-1"
}

variable "project_name" {
  description = "Name prefix for infrastructure resources."
  type        = string
  default     = "mlops-ticket-triage-platform"
}

variable "container_image" {
  description = "Full container image URI. Leave empty to use the created ECR repo with :latest."
  type        = string
  default     = ""
}

variable "container_port" {
  description = "Port exposed by the FastAPI container."
  type        = number
  default     = 8000
}

variable "desired_count" {
  description = "Desired number of ECS tasks."
  type        = number
  default     = 2
}

variable "task_cpu" {
  description = "Fargate task CPU units."
  type        = number
  default     = 512
}

variable "task_memory" {
  description = "Fargate task memory in MB."
  type        = number
  default     = 1024
}

variable "vpc_id" {
  description = "Existing VPC ID where the ECS service should run."
  type        = string
}

variable "public_subnet_ids" {
  description = "Existing public subnet IDs for Fargate tasks."
  type        = list(string)
}

variable "allowed_cidr_blocks" {
  description = "CIDR blocks allowed to reach the service port. Restrict this for real deployments."
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

