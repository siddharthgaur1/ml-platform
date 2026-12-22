import io
import json

import numpy as np
import pytest

from ml_platform.fraud.canary import gate

RNG = np.random.default_rng(0)
HEALTHY = np.array([0.1, 0.3, 0.25, 0.15, 0.08, 0.05, 0.03, 0.01, 0.005, 0.005, 0.02])


def sample(p, n):
    return RNG.multinomial(n, p / p.sum()).tolist()


def test_same_distribution_promotes_even_at_the_minimum_sample():
    decisions = {gate.judge(sample(HEALTHY, 900), sample(HEALTHY, 300)).decision for _ in range(200)}
    assert decisions == {"promote"}


def test_shifted_scores_roll_back():
    assert gate.judge(sample(HEALTHY, 900), sample(np.roll(HEALTHY, 2), 300)).decision == "rollback"


def test_thin_canary_is_not_judged():
    assert gate.judge(sample(HEALTHY, 900), sample(HEALTHY, 299 - 20)).decision == "insufficient"


def test_no_canary_series_is_insufficient_not_a_crash():
    assert gate.judge(sample(HEALTHY, 900), []).decision == "insufficient"


def test_bucket_counts_undoes_cumulative_buckets_in_numeric_order(monkeypatch):
    # "+Inf" and string ordering are the two ways to get this subtly wrong.
    result = [{"metric": {"le": le}, "value": [0, v]} for le, v in
              [("+Inf", "10"), ("0.1", "7"), ("0.02", "4")]]
    body = json.dumps({"data": {"result": result}}).encode()
    seen = {}

    def fake(url, timeout):
        seen["url"] = url
        return io.BytesIO(body)

    monkeypatch.setattr(gate.urllib.request, "urlopen", fake)
    assert gate.bucket_counts("http://prom", "abc", "5m") == [4.0, 3.0, 3.0]
    assert "abc" in seen["url"]


@pytest.mark.parametrize("fetch_error", [True, False])
def test_unmeasurable_canary_fails_closed(monkeypatch, fetch_error):
    def counts(*_):
        if fetch_error:
            raise OSError("prometheus down")
        return []

    monkeypatch.setattr(gate, "bucket_counts", counts)
    monkeypatch.setattr("sys.argv", ["gate", "--prometheus", "x", "--stable", "a", "--canary", "b",
                                     "--timeout", "0"])
    assert gate.main() == 1
