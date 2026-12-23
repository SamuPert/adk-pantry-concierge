variable "project_id" {
  description = "Google Cloud project ID."
  type        = string
}

variable "region" {
  description = "Google Cloud region for Cloud Run, Artifact Registry, and GCS artifacts."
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

variable "pantry_fast_model" {
  description = "Fast/routing Gemini model tier for coordinator, grocery_shopper, and budget_auditor."
  type        = string
  default     = "gemini-2.5-flash"
}

variable "pantry_planning_model" {
  description = "Reasoning/planning Gemini model tier for meal_planner and budget_optimizer."
  type        = string
  default     = "gemini-2.5-pro"
}

variable "vertex_location" {
  description = "Vertex AI model location (e.g., global or region)."
  type        = string
  default     = "global"
}

variable "session_service_uri" {
  description = "External session backend URI for Cloud Run (e.g., agentengine://... or postgresql+asyncpg://...). Defaults to local ephemeral SQLite only if omitted."
  type        = string
  default     = ""
}

variable "memory_service_uri" {
  description = "External memory backend URI for Cloud Run (e.g., agentengine://...). Defaults to local ephemeral SQLite only if omitted."
  type        = string
  default     = ""
}

variable "otlp_endpoint" {
  description = "Optional OTLP HTTP collector endpoint; Cloud Trace export is enabled by default via PANTRY_OTEL_TO_CLOUD=true."
  type        = string
  default     = ""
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
