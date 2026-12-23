variable "project_id" {
  description = "Google Cloud project ID."
  type        = string
}

variable "region" {
  description = "Google Cloud region for Cloud Run and Artifact Registry."
  type        = string
  default     = "europe-west1"
}

variable "service_name" {
  description = "Cloud Run service name."
  type        = string
  default     = "adk-pantry-concierge"
}

variable "container_image" {
  description = "Full Artifact Registry container image URI to deploy."
  type        = string
}

variable "pantry_model" {
  description = "Gemini model name used by the concierge agents."
  type        = string
  default     = "gemini-2.5-flash"
}

variable "vertex_location" {
  description = "Vertex AI model location (e.g., global or region)."
  type        = string
  default     = "global"
}

variable "min_instances" {
  description = "Minimum Cloud Run instances (0 scales to zero)."
  type        = number
  default     = 0
}

variable "max_instances" {
  description = "Maximum Cloud Run instances."
  type        = number
  default     = 5
}
