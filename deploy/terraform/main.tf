# The platform under the application: a local Kubernetes cluster with Argo CD,
# Argo Rollouts and Prometheus. Runs on Docker and costs nothing.
#
#   terraform -chdir=deploy/terraform init
#   terraform -chdir=deploy/terraform apply
#
# Terraform stops here on purpose. It owns what changes monthly; Argo CD owns what
# changes daily (deploy/gitops). Two tools reconciling the same object fight.

terraform {
  required_version = ">= 1.6"
  required_providers {
    kind = {
      source  = "tehcyx/kind"
      version = "~> 0.8"
    }
    helm = {
      source  = "hashicorp/helm"
      version = "~> 2.17"
    }
  }
}

variable "cluster_name" {
  type    = string
  default = "ml-platform"
}

variable "workers" {
  type        = number
  default     = 2
  description = "Two make pod spreading and the PodDisruptionBudget meaningful. CI uses one."
}

resource "kind_cluster" "this" {
  name           = var.cluster_name
  wait_for_ready = true

  kind_config {
    kind        = "Cluster"
    api_version = "kind.x-k8s.io/v1alpha4"

    node {
      role = "control-plane"
    }
    dynamic "node" {
      for_each = range(var.workers)
      content {
        role = "worker"
      }
    }
  }
}

provider "helm" {
  kubernetes {
    host                   = kind_cluster.this.endpoint
    client_certificate     = kind_cluster.this.client_certificate
    client_key             = kind_cluster.this.client_key
    cluster_ca_certificate = kind_cluster.this.cluster_ca_certificate
  }
}

resource "helm_release" "argocd" {
  name             = "argocd"
  namespace        = "argocd"
  create_namespace = true
  repository       = "https://argoproj.github.io/argo-helm"
  chart            = "argo-cd"
  version          = "7.8.2"
  timeout          = 600
  values = [yamlencode({
    dex            = { enabled = false }
    notifications  = { enabled = false }
    applicationSet = { replicas = 0 }
    # Default is 180s; a demo should not wait three minutes for each release.
    configs = { cm = { "timeout.reconciliation" = "15s" } }
  })]
}

resource "helm_release" "rollouts" {
  name             = "argo-rollouts"
  namespace        = "argo-rollouts"
  create_namespace = true
  repository       = "https://argoproj.github.io/argo-helm"
  chart            = "argo-rollouts"
  version          = "2.39.1"
  timeout          = 600
}

resource "helm_release" "monitoring" {
  name             = "monitoring"
  namespace        = "monitoring"
  create_namespace = true
  repository       = "https://prometheus-community.github.io/helm-charts"
  chart            = "kube-prometheus-stack"
  version          = "69.3.0"
  timeout          = 900
  values = [yamlencode({
    alertmanager = { enabled = false } # nowhere to send alerts from a laptop
    grafana      = { adminPassword = "admin" }
    prometheus   = { prometheusSpec = { retention = "6h" } }
  })]
}

output "context" {
  value = "kind-${var.cluster_name}"
}
