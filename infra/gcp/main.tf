# NoShow on Google Cloud: the API on Cloud Run, a nightly scoring job, results in BigQuery.

terraform {
  required_version = ">= 1.6"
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

locals {
  services = [
    "artifactregistry.googleapis.com",
    "bigquery.googleapis.com",
    "cloudscheduler.googleapis.com",
    "run.googleapis.com",
    "storage.googleapis.com",
  ]
  image = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}/noshow:${var.image_tag}"
}

resource "google_project_service" "enabled" {
  for_each           = toset(local.services)
  service            = each.value
  disable_on_destroy = false
}

resource "google_artifact_registry_repository" "images" {
  repository_id = "noshow"
  format        = "DOCKER"
  location      = var.region

  cleanup_policies {
    id     = "keep-last-ten"
    action = "KEEP"
    most_recent_versions {
      keep_count = 10
    }
  }

  depends_on = [google_project_service.enabled]
}

# Trained models and incoming bookings. Versioned, so that a bad model can be rolled back.
resource "google_storage_bucket" "data" {
  name                        = "${var.project_id}-noshow"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      num_newer_versions = 5
    }
    action {
      type = "Delete"
    }
  }
}

resource "google_bigquery_dataset" "scores" {
  dataset_id = "noshow"
  location   = var.region
}

resource "google_bigquery_table" "scores" {
  dataset_id          = google_bigquery_dataset.scores.dataset_id
  table_id            = "scores"
  deletion_protection = var.deletion_protection
  clustering          = ["hotel_id"]

  time_partitioning {
    type  = "DAY"
    field = "arrival_date"
  }

  schema = jsonencode([
    { name = "reservation_id", type = "STRING", mode = "REQUIRED" },
    { name = "hotel_id", type = "STRING", mode = "REQUIRED" },
    { name = "arrival_date", type = "DATE", mode = "REQUIRED" },
    { name = "cancel_probability", type = "FLOAT", mode = "REQUIRED" },
  ])
}

# One identity for the workloads, limited to this bucket and this dataset
resource "google_service_account" "runtime" {
  account_id   = "noshow-runtime"
  display_name = "NoShow API and scoring job"
}

resource "google_storage_bucket_iam_member" "runtime" {
  bucket = google_storage_bucket.data.name
  role   = "roles/storage.objectUser"
  member = google_service_account.runtime.member
}

resource "google_bigquery_dataset_iam_member" "runtime" {
  dataset_id = google_bigquery_dataset.scores.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = google_service_account.runtime.member
}

resource "google_cloud_run_v2_service" "api" {
  name                = "noshow-api"
  location            = var.region
  deletion_protection = var.deletion_protection

  template {
    service_account = google_service_account.runtime.email

    scaling {
      min_instance_count = 0
      max_instance_count = 3
    }

    containers {
      image = local.image
      ports {
        container_port = 8000
      }
      env {
        name  = "NOSHOW_MODEL"
        value = "/data/models/model_group.joblib"
      }
      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
      }
      startup_probe {
        http_get {
          path = "/health"
        }
        initial_delay_seconds = 5
        failure_threshold     = 10
      }
      volume_mounts {
        name       = "data"
        mount_path = "/data"
      }
    }

    volumes {
      name = "data"
      gcs {
        bucket    = google_storage_bucket.data.name
        read_only = true
      }
    }
  }
}

# The API is private: only the listed callers may invoke it
resource "google_cloud_run_v2_service_iam_member" "callers" {
  for_each = toset(var.api_callers)
  name     = google_cloud_run_v2_service.api.name
  location = var.region
  role     = "roles/run.invoker"
  member   = each.value
}

resource "google_cloud_run_v2_job" "monitor" {
  name                = "noshow-drift"
  location            = var.region
  deletion_protection = var.deletion_protection

  template {
    template {
      service_account = google_service_account.runtime.email
      max_retries     = 1

      containers {
        image   = local.image
        command = ["uv", "run", "--no-dev", "python", "-m", "noshow.monitor"]
        args    = ["--dataset", "group", "--root", "/data", "--fail-on-alert"]
        resources {
          limits = {
            cpu    = "2"
            memory = "4Gi"
          }
        }
        volume_mounts {
          name       = "data"
          mount_path = "/data"
        }
      }

      volumes {
        name = "data"
        gcs {
          bucket = google_storage_bucket.data.name
        }
      }
    }
  }
}

resource "google_service_account" "scheduler" {
  account_id   = "noshow-scheduler"
  display_name = "Starts the NoShow drift job"
}

resource "google_cloud_run_v2_job_iam_member" "scheduler" {
  name     = google_cloud_run_v2_job.monitor.name
  location = var.region
  role     = "roles/run.invoker"
  member   = google_service_account.scheduler.member
}

resource "google_cloud_scheduler_job" "nightly" {
  name      = "noshow-drift-nightly"
  region    = var.region
  schedule  = "30 4 * * *"
  time_zone = "Europe/Paris"

  http_target {
    http_method = "POST"
    uri         = "https://run.googleapis.com/v2/${google_cloud_run_v2_job.monitor.id}:run"
    oauth_token {
      service_account_email = google_service_account.scheduler.email
    }
  }

  depends_on = [google_project_service.enabled]
}
