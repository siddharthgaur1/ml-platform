"""Steady, realistic scoring traffic. Runs in the cluster on the scorer image.

A new connection per request, because kube-proxy balances connections: with
keep-alive the canary would get whichever clients happened to land on it.
"""
import itertools
import json
import os
import threading
import time
import urllib.error
import urllib.request

from ml_platform.fraud.training.generate_data import generate

URL, KEY, RPS = os.environ["URL"], os.environ["API_KEY"], float(os.environ["RPS"])
WORKERS = 16
FIELDS = ("transaction_id", "user_id", "amount", "merchant_category", "hour",
          "device_id", "location_hash", "user_age_days")

rows = itertools.cycle(generate(60, 200, 0.02, seed=7))
lock = threading.Lock()
counts: dict[str, int] = {}


def worker(offset: float) -> None:
    due = time.monotonic() + offset
    while True:
        time.sleep(max(0.0, due - time.monotonic()))
        due = max(due + WORKERS / RPS, time.monotonic() - 1)
        with lock:
            row = next(rows)
        body = json.dumps({f: row[f] for f in FIELDS}).encode()
        req = urllib.request.Request(
            URL, body, {"Content-Type": "application/json", "X-API-Key": KEY, "Connection": "close"})
        started = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                outcome = str(resp.status)
        except urllib.error.HTTPError as exc:
            outcome = str(exc.code)
        except OSError as exc:
            outcome = type(exc).__name__
        with lock:
            counts[outcome] = counts.get(outcome, 0) + 1
            if time.monotonic() - started > 0.25:
                counts["slow"] = counts.get("slow", 0) + 1


for i in range(WORKERS):
    threading.Thread(target=worker, args=(i / RPS,), daemon=True).start()
while True:
    time.sleep(5)
    print(json.dumps(counts), flush=True)
