import numpy as np
import pandas as pd

from ml_platform.monitoring.detectors.data_drift import (
    chi2_test,
    detect_data_drift,
    detect_feature_drift,
    holm_reject,
    ks_test,
    psi,
    wasserstein,
)


def test_ks_no_drift_on_identical_distributions():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 1000)
    cur = rng.normal(0, 1, 1000)
    result = ks_test(ref, cur)
    assert result["p_value"] > 0.05


def test_ks_detects_shifted_distribution():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 1000)
    cur = rng.normal(5, 1, 1000)
    result = ks_test(ref, cur)
    assert result["p_value"] < 0.05
    assert result["drift_score"] > 0.5


def test_chi2_detects_categorical_drift():
    rng = np.random.default_rng(0)
    ref = rng.choice(["a", "b", "c"], size=1000, p=[0.8, 0.1, 0.1])
    cur = rng.choice(["a", "b", "c"], size=1000, p=[0.1, 0.1, 0.8])
    result = chi2_test(ref, cur)
    assert result["p_value"] < 0.05


def test_chi2_no_drift_same_distribution():
    rng = np.random.default_rng(1)
    ref = rng.choice(["a", "b", "c"], size=1000, p=[0.5, 0.3, 0.2])
    cur = rng.choice(["a", "b", "c"], size=1000, p=[0.5, 0.3, 0.2])
    result = chi2_test(ref, cur)
    assert result["p_value"] > 0.05


def test_wasserstein_detects_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 1000)
    cur = rng.normal(3, 1, 1000)
    result = wasserstein(ref, cur)
    assert result["drift_score"] > 1.0


def test_psi_flags_large_shift_and_not_identical():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 2000)
    same = rng.normal(0, 1, 2000)
    shifted = rng.normal(3, 1, 2000)
    assert psi(ref, same)["drift_score"] < 0.1
    assert psi(ref, shifted)["drift_score"] > 0.2


def test_detect_feature_drift_categorical_dispatch():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.choice(["x", "y"], size=500))
    cur = pd.Series(rng.choice(["x", "y"], size=500))
    result = detect_feature_drift(ref.to_numpy(), cur.to_numpy(), categorical_method="chi2")
    assert result["method"] == "chi2"


def test_detect_data_drift_end_to_end():
    rng = np.random.default_rng(0)
    ref_df = pd.DataFrame({
        "amount": rng.normal(50, 10, 1000),
        "category": rng.choice(["a", "b"], 1000),
    })
    cur_df = pd.DataFrame({
        "amount": rng.normal(200, 10, 500),  # heavily drifted
        "category": rng.choice(["a", "b"], 500),  # not drifted
    })
    results = detect_data_drift(ref_df, cur_df)
    assert results["amount"]["is_drifted"] is True
    assert results["amount"]["severity"] == "CRITICAL"


def test_holm_matches_a_worked_example():
    # Thresholds are 0.05/4, /3, /2, /1. 0.03 fails at 0.025, which stops the
    # procedure, so 0.04 is not rejected even though 0.04 < 0.05.
    assert holm_reject([0.01, 0.04, 0.03, 0.005], 0.05) == [True, False, False, True]


def test_correction_controls_false_alarms_across_many_features():
    rng = np.random.default_rng(1)

    def false_alarm_rate(correction):
        hits = 0
        for _ in range(200):
            ref = pd.DataFrame(rng.normal(size=(300, 11)))
            cur = pd.DataFrame(rng.normal(size=(300, 11)))
            report = detect_data_drift(ref, cur, correction=correction)
            hits += any(r["is_drifted"] for r in report.values())
        return hits / 200

    assert false_alarm_rate("none") > 0.25
    assert false_alarm_rate("holm") < 0.10


def test_correction_keeps_a_real_shift():
    rng = np.random.default_rng(2)
    ref = pd.DataFrame(rng.normal(size=(500, 11)))
    cur = pd.DataFrame(rng.normal(size=(500, 11)))
    cur[3] += 0.5
    report = detect_data_drift(ref, cur)
    assert [c for c, r in report.items() if r["is_drifted"]] == [3]
