"""Release good and bad versions through the real pipeline and check what happens.

    terraform -chdir=deploy/terraform apply      # the platform
    python deploy/gitops/e2e/run.py              # this

A release is a Git commit to an in-cluster server. Argo CD deploys it, Argo
Rollouts sends it 25% of live traffic, and the analysis decides. This script only
commits and watches; it never tells the cluster what to do. Exits non-zero if any
version ends up anywhere it should not.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
IMAGE = "ml-platform/fraud-scorer"
CLUSTER = "ml-platform"
KEY = "e2e-key"
ROLLOUT = "fraud-fraud-scorer"
GIT_IN_CLUSTER = "http://gitea.gitea:3000/demo/ml-platform.git"
GIT_LOCAL = "http://demo:demo-password@localhost:3300/demo/ml-platform.git"
WARMUP_S = 150

# name, what the commit changes in values.yaml, expected outcome
RELEASES = [
    ("good", {"tag: v1": "tag: good"}, "promoted"),
    ("reordered", {"tag: good": "tag: reordered"}, "rolled back"),
    ("truncated", {"tag: good": "tag: truncated"}, "rolled back"),
    # Same image, wrong config: every request waits 400 ms for a batch to fill.
    ("slow-config", {"rateLimitPerMin: 24000": "rateLimitPerMin: 24000\n  modelBatchWaitMs: 400"}, "rolled back"),
]


def sh(*cmd: str, stdin: str | None = None, check: bool = True, cwd: Path = ROOT) -> str:
    done = subprocess.run(cmd, input=stdin, capture_output=True, text=True, cwd=cwd)
    if check and done.returncode:
        raise RuntimeError(f"{' '.join(cmd)}\n{done.stdout}{done.stderr}")
    return done.stdout


def kubectl(*args: str, **kw) -> str:
    return sh("kubectl", "--context", f"kind-{CLUSTER}", *args, **kw)


def get(*args: str) -> dict:
    out = kubectl("get", *args, "-o", "json", check=False)
    return json.loads(out) if out else {}


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wait(what: str, ready, timeout: float, every: float = 3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := ready():
            return value
        time.sleep(every)
    raise TimeoutError(f"gave up after {timeout:.0f}s waiting for {what}")


def prometheus(query: str) -> float:
    path = ("/api/v1/namespaces/monitoring/services/monitoring-kube-prometheus-prometheus:9090"
            "/proxy/api/v1/query?" + urllib.parse.urlencode({"query": query}))
    result = json.loads(kubectl("get", "--raw", path))["data"]["result"]
    return float(result[0]["value"][1]) if result else 0.0


# --- setup ------------------------------------------------------------------

def build_images() -> None:
    sh(sys.executable, "scripts/make_release_models.py", "--out", "build/models")
    sh("docker", "build", "-q", "-f", "deploy/fraud/Dockerfile", "--target", "runtime",
       "-t", f"{IMAGE}:base", ".")
    tags = []
    for model in sorted(p.name for p in (ROOT / "build/models").iterdir()):
        tags.append(f"{IMAGE}:{model}")
        sh("docker", "build", "-q", "-f", str(HERE / "release-model.Dockerfile"),
           "--build-arg", f"BASE={IMAGE}:base", "--build-arg", f"MODEL={model}",
           "-t", tags[-1], "build/models")
    sh("kind", "load", "docker-image", "--name", CLUSTER, *tags)


def start_git_server(work: Path) -> subprocess.Popen:
    kubectl("apply", "-f", str(HERE / "gitea.yaml"))
    kubectl("-n", "gitea", "rollout", "status", "deploy/gitea", "--timeout=300s")
    kubectl("-n", "gitea", "exec", "deploy/gitea", "--", "gitea", "admin", "user", "create",
            "--username", "demo", "--password", "demo-password", "--email", "demo@example.com",
            "--must-change-password=false")
    forward = subprocess.Popen(
        ["kubectl", "--context", f"kind-{CLUSTER}", "-n", "gitea", "port-forward", "svc/gitea", "3300:3000"],
        stdout=subprocess.DEVNULL)
    time.sleep(3)
    sh("git", "clone", "-q", "--no-local", str(ROOT), str(work))
    sh("git", "config", "user.name", "release-bot", cwd=work)
    sh("git", "config", "user.email", "release-bot@example.com", cwd=work)
    sh("git", "push", "-q", GIT_LOCAL, "HEAD:refs/heads/master", cwd=work)
    return forward


def start_app() -> None:
    kubectl("create", "namespace", "fraud")
    kubectl("-n", "fraud", "create", "secret", "generic", "fraud-api-keys", f"--from-literal=api-keys={KEY}")
    for app in sorted((ROOT / "deploy/gitops/apps").glob("*.yaml")):
        manifest = re.sub(r"repoURL: .*", f"repoURL: {GIT_IN_CLUSTER}", app.read_text())
        kubectl("apply", "-f", "-", stdin=manifest)
    wait("v1 to become healthy", lambda: rollout().get("status", {}).get("phase") == "Healthy", 600)


def start_traffic() -> None:
    kubectl("-n", "fraud", "create", "configmap", "traffic", f"--from-file={HERE / 'traffic.py'}")
    pod = {
        "apiVersion": "v1", "kind": "Pod", "metadata": {"name": "traffic", "namespace": "fraud"},
        "spec": {
            "containers": [{
                "name": "traffic", "image": f"{IMAGE}:v1", "command": ["python", "/t/traffic.py"],
                "env": [{"name": "URL", "value": f"http://{ROLLOUT}:8000/score"},
                        {"name": "API_KEY", "value": KEY}, {"name": "RPS", "value": "30"}],
                "volumeMounts": [{"name": "t", "mountPath": "/t"}]}],
            "volumes": [{"name": "t", "configMap": {"name": "traffic"}}]}}
    kubectl("apply", "-f", "-", stdin=json.dumps(pod))


# --- releases ---------------------------------------------------------------

def rollout() -> dict:
    return get("-n", "fraud", "rollout", ROLLOUT)


def push(work: Path) -> None:
    sh("git", "push", "-q", GIT_LOCAL, "HEAD:refs/heads/master", cwd=work)


def failed_checks(canary: str) -> list[dict]:
    """Which analysis metrics failed for this version, and with what evidence."""
    failed = []
    for run in get("-n", "fraud", "analysisruns").get("items", []):
        if run["metadata"]["labels"].get("rollouts-pod-template-hash") != canary:
            continue
        for result in run.get("status", {}).get("metricResults", []):
            if result["phase"] not in ("Failed", "Error"):
                continue
            last = result.get("measurements", [{}])[-1]
            evidence = last.get("value") or last.get("message", "")
            if job := last.get("metadata", {}).get("job-name"):
                evidence = kubectl("-n", "fraud", "logs", f"job/{job}", check=False).strip()
            failed.append({"check": result["name"], "evidence": evidence})
    return failed


def release(work: Path, name: str, edits: dict[str, str], expected: str) -> dict:
    values = work / "deploy/gitops/values.yaml"
    text = values.read_text()
    for old, new in edits.items():
        assert old in text, f"{old!r} not in values.yaml"
        text = text.replace(old, new)
    values.write_text(text)
    before = rollout()["status"]["currentPodHash"]
    seen = client_totals()
    sh("git", "commit", "-qam", f"release {name}", cwd=work)
    push(work)
    pushed = time.monotonic()
    say(f"{name}: committed")

    canary = wait("Argo CD to pick up the commit",
                  lambda: (h := rollout()["status"].get("currentPodHash")) != before and h, 180)
    say(f"{name}: canary {canary} created")

    def decided():
        status = rollout()["status"]
        if status.get("abort"):
            return "rolled back"
        if status.get("stableRS") == canary and status.get("phase") == "Healthy":
            return "promoted"
        return None

    outcome = wait("a decision", decided, 900)
    seconds = round(time.monotonic() - pushed)
    time.sleep(6)  # one scrape, so the counters below are complete
    by_version = 'sum(increase(fraud_score_requests_total{source="http"%s}[%ds]))'
    window = seconds + 10
    served = prometheus(by_version % (f',rollouts_pod_template_hash="{canary}"', window))
    total = prometheus(by_version % ("", window))
    result = {
        "release": name, "expected": expected, "outcome": outcome,
        "seconds_from_commit": seconds,
        "share_of_requests_on_new_version": round(served / total, 3) if total else None,
        "client_view": {k: v - seen.get(k, 0) for k, v in client_totals().items() if v > seen.get(k, 0)},
        "failed_checks": failed_checks(canary),
        "message": rollout()["status"].get("message", ""),
    }
    say(json.dumps(result))

    if outcome == "rolled back":
        # The cluster is already safe, but Git still asks for the bad version.
        sh("git", "revert", "--no-edit", "HEAD", cwd=work)
        push(work)
        wait("the revert to settle",
             lambda: (s := rollout()["status"]).get("phase") == "Healthy" and s["currentPodHash"] == before, 180)
        say(f"{name}: reverted in Git, healthy again")
    return result


def client_totals() -> dict[str, int]:
    """What callers saw, which includes failures the server never recorded."""
    line = kubectl("-n", "fraud", "logs", "traffic", "--tail=1").strip()
    return json.loads(line) if line else {}


def self_heals() -> bool:
    """Delete something by hand and see whether Git puts it back."""
    old = get("-n", "fraud", "pdb", ROLLOUT)["metadata"]["uid"]
    kubectl("-n", "fraud", "delete", "pdb", ROLLOUT)
    wait("Argo CD to restore the PDB",
         lambda: get("-n", "fraud", "pdb", ROLLOUT).get("metadata", {}).get("uid") not in (None, old), 120)
    return True


def diagnose() -> None:
    for args in (["-n", "argocd", "get", "applications", "-o", "yaml"],
                 ["-n", "fraud", "get", "pods,rollouts,analysisruns", "-o", "wide"],
                 ["-n", "fraud", "describe", "rollout"],
                 ["-n", "fraud", "get", "events", "--sort-by=.lastTimestamp"],
                 ["-n", "fraud", "logs", "-l", "app.kubernetes.io/name=fraud-scorer", "--tail=20"],
                 ["-n", "fraud", "logs", "traffic", "--tail=3"]):
        print(f"\n$ kubectl {' '.join(args)}\n{kubectl(*args, check=False)[-6000:]}", flush=True)


def main() -> int:
    results: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "repo"
        forward = None
        try:
            say("building images")
            build_images()
            say("starting the Git server")
            forward = start_git_server(work)
            say("deploying v1 through Argo CD")
            start_app()
            start_traffic()
            healed = self_heals()
            say(f"self-heal: {healed}; warming up for {WARMUP_S}s")
            time.sleep(WARMUP_S)
            for args in RELEASES:
                results.append(release(work, *args))
        except Exception as exc:
            say(f"FAILED: {exc}")
            diagnose()
            return 1
        finally:
            (ROOT / "build/e2e-results.json").write_text(json.dumps(results, indent=2) + "\n")
            if forward:
                forward.terminate()

    print("\n| release | expected | outcome | commit to decision | requests on new version | requests that failed for callers | failed checks |")
    print("|---|---|---|---|---|---|---|")
    for r in results:
        ok = r["client_view"].get("200", 0)
        lost = sum(n for k, n in r["client_view"].items() if k not in ("200", "slow"))
        checks = ", ".join(c["check"] for c in r["failed_checks"]) or "-"
        print(f"| {r['release']} | {r['expected']} | {r['outcome']} | {r['seconds_from_commit']} s "
              f"| {r['share_of_requests_on_new_version']:.1%} | {lost} of {ok + lost} | {checks} |")
    return int(any(r["outcome"] != r["expected"] for r in results))


if __name__ == "__main__":
    sys.exit(main())
