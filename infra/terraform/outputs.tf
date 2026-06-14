output "ecr_repository_url" {
  description = "ECR repository URL for pushing application images."
  value       = aws_ecr_repository.app.repository_url
}

output "ecs_cluster_name" {
  description = "ECS cluster name."
  value       = aws_ecs_cluster.app.name
}

output "ecs_service_name" {
  description = "ECS service name."
  value       = aws_ecs_service.app.name
}

output "service_security_group_id" {
  description = "Security group attached to the ECS service."
  value       = aws_security_group.service.id
}

