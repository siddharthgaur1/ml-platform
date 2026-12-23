"""How often is the canary gate right, and what does it miss?

Scores unseen traffic with real model bundles, then replays the gate on random
splits of it. Offline on purpose: thousands of decisions in under a minute,
where a cluster gives a handful. The cluster run (deploy/gitops/) then checks
that the wiring makes the same decisions.

    python scripts/canary_gate_power.py
"""
from __future__ import annotations

import numpy as np
from make_release_models import build, features, fit
from sklearn.metrics import roc_auc_score

from ml_platform.fraud.api.metrics import SCORE_VALUE
from ml_platform.fraud.canary.gate import judge
from ml_platform.fraud.common.features import FEATURE_NAMES

MONEY = [FEATURE_NAMES.index(f) for f in ("amount", "avg5", "avg10", "avg30", "std10")]
EDGES = [0.0, *SCORE_VALUE._kwargs["buckets"]]
TRIALS = 500
SIZES = (300, 1000)


def score(bundle: dict, X: np.ndarray) -> np.ndarray:
    iso = bundle["iso_scaler"].transform(-bundle["iso"].score_samples(X).reshape(-1, 1)).ravel()
    w = bundle["xgb_weight"]
    return w * bundle["xgb"].predict_proba(X)[:, 1] + (1 - w) * iso


def main() -> None:
    rng = np.random.default_rng(0)
    traffic, y = features(seed=99)
    keep = rng.choice(len(traffic), 10_000, replace=False)
    traffic, y = traffic[keep], y[keep]

    def scaled(factor: float) -> np.ndarray:
        X, labels = features(seed=43)
        X[:, MONEY] *= factor
        return score(fit(X, labels, "x"), traffic)

    stable = score(build("v1"), traffic)
    good = score(build("good"), traffic)
    cases = {
        "identical model": ("promote", stable),
        "healthy retrain (seed 43)": ("promote", good),
        "healthy retrain (seed 45)": ("promote", score(fit(*features(seed=45), "x"), traffic)),
        "feature columns reversed": ("rollback", score(build("reordered"), traffic)),
        "trained on paise (x100)": ("rollback", scaled(100)),
        "amounts off by x1.5": ("rollback", scaled(1.5)),
        "right shape, random ranking": ("rollback", rng.permutation(good)),
    }
    print(f"{TRIALS} replays per cell; canary n as shown, stable 3n (a 25% canary)\n")
    print("| new version | should | AUC | flagged | " + " | ".join(f"rolled back, n={n}" for n in SIZES) + " |")
    print("|---|---|---|---|" + "---|" * len(SIZES))
    for name, (want, canary) in cases.items():
        cells = []
        for n in SIZES:
            rolled = 0
            for _ in range(TRIALS):
                a = np.histogram(rng.choice(stable, 3 * n), bins=EDGES)[0]
                b = np.histogram(rng.choice(canary, n), bins=EDGES)[0]
                rolled += judge(a.tolist(), b.tolist()).decision == "rollback"
            cells.append(f"{rolled / TRIALS:.1%}")
        auc, flagged = roc_auc_score(y, canary), (canary >= 0.7).mean()
        print(f"| {name} | {want} | {auc:.3f} | {flagged:.2%} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
