terraform {
  required_version = ">= 1.6.0"

  # Remote GCS state backend; configure bucket/prefix via:
  #   terraform init -backend-config="bucket=<state-bucket>" -backend-config="prefix=pantry-concierge"
  backend "gcs" {}

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}
