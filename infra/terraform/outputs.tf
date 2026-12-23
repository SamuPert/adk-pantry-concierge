output "service_url" {
  description = "HTTPS URL of the deployed Cloud Run concierge service."
  value       = google_cloud_run_v2_service.concierge.uri
}

output "runtime_service_account_email" {
  description = "Least-privilege runtime service account email."
  value       = google_service_account.runtime.email
}

output "artifact_registry_repository" {
  description = "Artifact Registry Docker repository path."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.containers.repository_id}"
}

output "artifacts_bucket_name" {
  description = "GCS bucket name for persistent ADK meal plan artifacts."
  value       = google_storage_bucket.artifacts.name
}
