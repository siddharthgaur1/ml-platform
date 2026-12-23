"""Score-distribution gate for a canary: exit 0 to promote, 1 to roll back.

Run by Argo Rollouts as a Job (deploy/helm/fraud-scorer/templates/analysis.yaml).
Error rate and latency are separate Prometheus queries; this covers the failure
they cannot see, a model that is fast, returns 200, and is wrong.

True fraud labels arrive weeks later, so accuracy is not available here. What is
available is that both versions serve a random split of the same live traffic, so
a healthy retrain should produce roughly the same score distribution. That makes
stable the control group, and is why the comparison is not against the training
reference: a real change in traffic moves both versions and must not block a
release.

What it cannot catch: a model that ranks badly but keeps the same score shape.
scripts/canary_gate_power.py measures that miss instead of hiding it.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass

MAX_PSI = 0.2  # the usual "significant shift" band, and this repo's WARNING level
MIN_SAMPLES = 300  # per version; see scripts/canary_gate_power.py for the choice


@dataclass
class Verdict:
    decision: str  # promote | rollback | insufficient
    psi: float
    noise: float
    stable_n: int
    canary_n: int


def judge(
    stable: list[float], canary: list[float],
    max_psi: float = MAX_PSI, min_samples: int = MIN_SAMPLES,
) -> Verdict:
    """Compare per-bucket counts from the two versions."""
    n, m = sum(stable), sum(canary)
    if n < min_samples or m < min_samples:
        return Verdict("insufficient", 0.0, 0.0, int(n), int(m))
    # Buckets neither version used carry no information and would inflate `noise`.
    used = [(a, b) for a, b in zip(stable, canary, strict=True) if a + b > 0]
    stable, canary = [a for a, _ in used], [b for _, b in used]
    k = len(used)
    # +0.5 keeps an empty bucket from producing an infinite PSI.
    p = [(c + 0.5) / (n + 0.5 * k) for c in stable]
    q = [(c + 0.5) / (m + 0.5 * k) for c in canary]
    psi = sum((b - a) * math.log(b / a) for a, b in zip(p, q, strict=True))
    # Two samples from the *same* distribution still have a PSI of about this,
    # so subtract it. Otherwise a small canary fails for being small.
    noise = (k - 1) * (1 / n + 1 / m)
    decision = "rollback" if psi - noise > max_psi else "promote"
    return Verdict(decision, round(psi, 4), round(noise, 4), int(n), int(m))


def bucket_counts(prometheus: str, pod_hash: str, window: str) -> list[float]:
    """Non-cumulative score-bucket counts for one version over `window`."""
    query = (
        "sum by (le) (increase(fraud_score_value_bucket{"
        f'source="http",rollouts_pod_template_hash="{pod_hash}"}}[{window}]))'
    )
    url = f"{prometheus}/api/v1/query?" + urllib.parse.urlencode({"query": query})
    with urllib.request.urlopen(url, timeout=10) as resp:
        series = json.load(resp)["data"]["result"]
    by_le = {float(s["metric"]["le"]): float(s["value"][1]) for s in series}
    cumulative = [by_le[le] for le in sorted(by_le)]
    return [max(b - a, 0.0) for a, b in zip([0.0, *cumulative], cumulative, strict=False)]


def wait_for_verdict(
    fetch: Callable[[], tuple[list[float], list[float]]],
    timeout_s: float, poll_s: float, min_samples: int, max_psi: float,
) -> Verdict:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            verdict = judge(*fetch(), max_psi=max_psi, min_samples=min_samples)
        except OSError as exc:  # Prometheus unreachable: keep trying until the deadline
            print(json.dumps({"error": str(exc)}), flush=True)
            verdict = Verdict("insufficient", 0.0, 0.0, 0, 0)
        if verdict.decision != "insufficient" or time.monotonic() >= deadline:
            return verdict
        time.sleep(poll_s)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prometheus", required=True)
    parser.add_argument("--stable", required=True, help="pod-template-hash of the stable version")
    parser.add_argument("--canary", required=True, help="pod-template-hash of the new version")
    parser.add_argument("--window", default="5m")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--poll", type=float, default=10)
    parser.add_argument("--min-samples", type=int, default=MIN_SAMPLES)
    parser.add_argument("--max-psi", type=float, default=MAX_PSI)
    args = parser.parse_args()

    verdict = wait_for_verdict(
        lambda: (
            bucket_counts(args.prometheus, args.stable, args.window),
            bucket_counts(args.prometheus, args.canary, args.window),
        ),
        args.timeout, args.poll, args.min_samples, args.max_psi,
    )
    print(json.dumps(asdict(verdict)), flush=True)
    # Fails closed: a version nobody could measure does not get more traffic.
    return 0 if verdict.decision == "promote" else 1


if __name__ == "__main__":
    sys.exit(main())
