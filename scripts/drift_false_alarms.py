"""How often does the drift detector cry wolf on clean data?

Splits real fraud feature vectors at random into reference and current, so any
"drift" reported is false by construction.

    python scripts/drift_false_alarms.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml_platform.fraud.common.features import FEATURE_NAMES
from ml_platform.fraud.training.generate_data import generate
from ml_platform.fraud.training.train import build_feature_matrix
from ml_platform.monitoring.detectors.data_drift import detect_data_drift

TRIALS, WINDOW = 1000, 500


def main() -> None:
    X, _ = build_feature_matrix(generate(500, 80, 0.02, seed=42))
    rng = np.random.default_rng(0)
    clean = {"none": 0, "holm": 0}
    caught = {"none": 0, "holm": 0}
    for _ in range(TRIALS):
        # Rows are disjoint, so the two windows are independent draws from one pool.
        rows = X[rng.choice(len(X), 2 * WINDOW, replace=False)]
        ref = pd.DataFrame(rows[:WINDOW], columns=FEATURE_NAMES)
        cur = pd.DataFrame(rows[WINDOW:], columns=FEATURE_NAMES)
        shifted = cur.assign(amount=cur["amount"] * 1.3)
        for correction in clean:
            report = detect_data_drift(ref, cur, correction=correction)
            clean[correction] += any(r["is_drifted"] for r in report.values())
            report = detect_data_drift(ref, shifted, correction=correction)
            caught[correction] += report["amount"]["is_drifted"]
    print(f"{TRIALS} trials, {WINDOW} rows per window, {len(FEATURE_NAMES)} features, threshold 0.05\n")
    print("| correction | false alarm on a clean window | catches amounts +30% |")
    print("|---|---|---|")
    for c in clean:
        print(f"| {c} | {clean[c] / TRIALS:.1%} | {caught[c] / TRIALS:.1%} |")


if __name__ == "__main__":
    main()
