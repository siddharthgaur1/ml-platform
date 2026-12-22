"""Build the model versions used to test the release pipeline.

    python scripts/make_release_models.py --out build/models

Each fault is one that has a plausible route into production, and each is meant
to be invisible to a different part of an ordinary health check:

  v1          the version already in production
  good        a healthy retrain on fresh data: must be promoted
  reordered   trained with the feature columns in reverse order. Starts, answers
              fast, returns 200, and its scores are close to meaningless
  truncated   trained without the last feature. Loads and passes readiness, then
              fails on the first real request
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier

from ml_platform.fraud.common.features import FEATURE_NAMES
from ml_platform.fraud.training.generate_data import generate
from ml_platform.fraud.training.train import build_feature_matrix

VARIANTS = ("v1", "good", "reordered", "truncated")


def features(seed: int, users: int = 500) -> tuple[np.ndarray, np.ndarray]:
    return build_feature_matrix(generate(users, 80, 0.02, seed=seed))


def fit(X: np.ndarray, y: np.ndarray, version: str) -> dict:
    """Same estimators and parameters as training/train.py's defaults."""
    xgb = XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1, eval_metric="auc", random_state=42,
        scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1),
    ).fit(X, y)
    iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=42).fit(X)
    scaler = MinMaxScaler(clip=True).fit(-iso.score_samples(X).reshape(-1, 1))
    return {"xgb": xgb, "iso": iso, "iso_scaler": scaler, "feature_names": FEATURE_NAMES,
            "version": version, "xgb_weight": 0.7, "threshold": 0.7}


def build(variant: str) -> dict:
    X, y = features(seed=42 if variant == "v1" else 43)
    if variant == "reordered":
        X = X[:, ::-1]
    if variant == "truncated":
        X = X[:, :-1]
    return fit(X, y, variant)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for variant in VARIANTS:
        path = args.out / variant / "model.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(build(variant), path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
