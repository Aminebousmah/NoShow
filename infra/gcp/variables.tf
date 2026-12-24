variable "project_id" {
  description = "Google Cloud project that receives the resources."
  type        = string
}

variable "region" {
  description = "Region of every resource. Paris by default."
  type        = string
  default     = "europe-west9"
}

variable "image_tag" {
  description = "Tag of the container image to deploy."
  type        = string
  default     = "latest"
}

variable "api_callers" {
  description = "Who may call the API, e.g. serviceAccount:front@my-project.iam.gserviceaccount.com."
  type        = list(string)
  default     = []
}

variable "deletion_protection" {
  description = "Refuse to destroy the table and the services."
  type        = bool
  default     = true
}
