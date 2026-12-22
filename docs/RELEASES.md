# How a model version reaches production

A release is a commit. Nobody runs `kubectl` or `helm` against the cluster.

```mermaid
flowchart LR
  code[push to master] --> img["image.yml<br/>train, build, scan, sign"] --> reg[(GHCR)]
  commit["commit: image.tag"] --> git[(Git)] --> argo[Argo CD] --> ro[Argo Rollouts]
  reg -. pulled by .-> ro
  ro -->|25% of traffic| canary[new version]
  ro -->|75%| stable[current version]
  canary & stable --> prom[(Prometheus)] --> gate{analysis}
  gate -->|pass| full[50%, then 100%]
  gate -->|any check fails| back[back to 0%]
```

| Layer | Owns | Where |
|---|---|---|
| Terraform | cluster, Argo CD, Argo Rollouts, Prometheus | `deploy/terraform` |
| Argo CD | everything the application needs, from Git | `deploy/gitops` |
| Argo Rollouts | shifting traffic, deciding, rolling back | `templates/analysis.yaml` in the chart |

The two workflows are not joined up: `image.yml` publishes a signed image, and a
person writes the commit that deploys it.

## Try it

Needs Docker, Terraform, kubectl, kind and Python 3.11. Everything is free and local.

```bash
pip install -e ".[fraud]"
terraform -chdir=deploy/terraform init
terraform -chdir=deploy/terraform apply -var workers=1
python deploy/gitops/e2e/run.py        # releases one good and three bad versions
terraform -chdir=deploy/terraform destroy
```

## What the canary checks

| Check | Fails when | Finds |
|---|---|---|
| `error-rate` | over 1% of canary requests fail | versions that crash |
| `slow-requests` | over 5% take longer than 250 ms | versions that are too slow |
| `score-distribution` | scores moved away from the current version's | versions that are wrong |

The third is the one specific to ML. A broken model can be fast and return 200 for
everything. Fraud labels arrive weeks late, so accuracy cannot be measured during a
release. But both versions serve a random split of the same traffic, so a healthy
retrain should score it about the same way.

It compares against the version currently serving, not against the training data. If
real traffic changes, both versions move together and the release is not blocked.

### How good is that check?

| new version | should | AUC | flagged | rolled back, n=300 | rolled back, n=1000 |
|---|---|---|---|---|---|
| identical model | promote | 1.000 | 1.82% | 0.0% | 0.0% |
| healthy retrain (seed 43) | promote | 1.000 | 1.82% | 0.0% | 0.0% |
| healthy retrain (seed 45) | promote | 1.000 | 1.82% | 0.0% | 0.0% |
| feature columns reversed | rollback | 0.473 | 94.65% | 100.0% | 100.0% |
| trained on paise (x100) | rollback | 1.000 | 1.79% | 100.0% | 100.0% |
| amounts off by x1.5 | rollback | 1.000 | 1.81% | 0.0% | 0.0% |
| right shape, random ranking | rollback | 0.491 | 1.82% | 0.0% | 0.0% |

`python scripts/canary_gate_power.py`: 500 replays per cell, on synthetic
data. The generator uses the current time, so the AUC and flagged columns move a little
between runs; the rollback columns did not across three.

- **It detects change, not harm.** The paise model still ranks fraud perfectly here,
  because an unseen device and an odd hour give synthetic fraud away without the
  amount. The gate blocks it anyway. That is the safer mistake, but it also means a
  deliberate improvement that moves scores a lot would need `canary.maxPsi` raised.
- **It misses small unit errors**, and by construction it misses any model whose
  ranking is wrong but whose score shape is right. Only labels can catch that.
- **Flag rate alone would not do.** It is almost identical for the healthy and the
  paise model.

## Measured on a cluster

<!-- e2e -->

## Decisions

**Why not Kubernetes' own rolling update?** It asks one question, "is the pod ready?".
Two of the bad versions above pass that.

**Why does no traffic mean no promotion?** The first two checks pass when there is
nothing to measure. The score gate waits for 300 requests per version and fails if
they never come, so silence cannot promote anything.

**Why does Git need a revert after a rollback?** Rollouts protects users in seconds
but does not edit Git, so Git still asks for the bad version. Until the revert, Argo
CD reports the app as degraded, which is the reminder to do it.

**Why fixed replicas here?** Without a service mesh, "25% of traffic" means "one pod in
four". An autoscaler changing the pod count would change the split mid-measurement.

**Why is there no cloud target?** It would cost money. The chart has no kind-specific
templates, but it has not been run on EKS or GKE.

## Alerts

Two objectives: 99.5% of requests succeed, and 95% finish within 250 ms. Alerts fire on
how fast the error budget is being spent (`files/slo-rules.yaml` explains the maths)
and are unit-tested with `promtool`. The demo cluster has no Alertmanager, so they show
in Prometheus but notify nobody.

One blind spot: requests shed by uvicorn's `--limit-concurrency` get a 503 before the
app sees them, so they are in neither the error rate nor its alert.

### When an alert fires

1. **Was there a release?** `kubectl argo rollouts get rollout fraud-fraud-scorer -n fraud`.
   If yes, `git revert` it first and investigate afterwards.
2. **Errors:** `kubectl -n fraud logs -l app.kubernetes.io/name=fraud-scorer --tail=50`,
   then `/health`, which says whether Redis or Postgres is unreachable.
3. **Slow:** compare `fraud_score_stage_latency_seconds` by stage. `model` means CPU, so add
   replicas. `redis_*` means Redis, where more replicas will not help.
4. **No traffic:** check the ServiceMonitor target in Prometheus before assuming an
   outage. Missing metrics and missing traffic look the same from here.
