output "api_url" {
  description = "Private URL of the scoring API."
  value       = google_cloud_run_v2_service.api.uri
}

output "bucket" {
  description = "Bucket for the models (models/) and the bookings (raw/)."
  value       = google_storage_bucket.data.url
}

output "image" {
  description = "Image name expected by Cloud Run."
  value       = local.image
}
