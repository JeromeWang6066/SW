#!/usr/bin/env python3
"""Independent, read-only replay of the published paired comparisons from local caches.

Uses NumPy and the original DC arrays. Does not import any training, correction,
scoring or reporting code. Run the separate standard-library summary audit too.
"""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "docs/profiles/taxi_dual_flow"
CACHE = ROOT / "logs/taxi_dual_flow"
FIRST, TEST, END = 5592 // 24, 7344 // 24, 8784 // 24
DAYS = np.arange(END)
WEEKEND = (DAYS + 4) % 7 >= 5  # 2016 started on Friday.


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def observed(flow, lock):
    raw = np.load(ROOT / f"data/raw/crosstres_extract/DC/TaxiDC_{flow}.npy", allow_pickle=False)
    meta = next(m for m in lock["datasets"] if m["city"] == "dc" and m["flow"] == flow)
    if sha256(raw.tobytes()).hexdigest() != meta["raw_sha256"]:
        raise ValueError(f"data mismatch for {flow}")
    k = int(raw.size * 0.999)
    cap = np.partition(raw.ravel(), k)[k]
    valid = raw.sum(axis=0) > 0
    high = raw[5832:5904].sum(axis=0)[valid] >= 150
    original = raw[:, valid].reshape(END, 24, -1)
    clipped = np.minimum(original, cap)
    # The online history went through the model's float32 normalization.
    history = (clipped.astype("f") / np.float32(cap) * np.float32(cap)).astype(float)
    return history, high, {"all": clipped[TEST:], "raw_all": original[TEST:]}


def predictions(job, calibration, signature):
    path = CACHE / (job + ".test.npy")
    prefix = CACHE / (job + ".history.npy")
    if (sha256(prefix.read_bytes()).hexdigest() != calibration["history_sha256"]
            or read(path.with_suffix(".json")) != {"lock": signature, "sha256": sha256(path.read_bytes()).hexdigest()}):
        raise ValueError(f"prediction mismatch for {job}")
    both = np.vstack([np.load(f, allow_pickle=False) for f in (prefix, path)])
    return both.astype(float).reshape(END - FIRST, 24, -1)


def fit(x, y, target):
    """Closed-form 2x2 ridge solution for all cells, then clock-hour shrinkage."""
    n = len(x) * 24
    p, z = x.reshape(n, -1), y.reshape(n, -1)
    xx, sx, xy, sy = (p * p).sum(0) + n, p.sum(0), (p * z).sum(0) + n, z.sum(0)
    a = (2 * n * xy - sx * sy) / (2 * n * xx - sx**2)
    b = (sy - a * sx) / (2 * n)
    hour = (y - a * x - b).sum(0) / (len(x) + 3)
    return a * target + b + hour


def replay(pred, history, high, beta):
    base = pred[TEST - FIRST:]
    rolling, vote = base.copy(), base.copy()
    for i, day in enumerate(range(TEST, END)):
        past = DAYS[(DAYS < day) & (WEEKEND == WEEKEND[day])][-3:]
        x, y = pred[past - FIRST], history[past]
        wins = np.zeros(len(high), dtype=int)
        for k in range(3):
            keep = np.arange(3) != k
            v = fit(x[keep], y[keep], x[k])
            wins += abs(v - y[k]).sum(0) <= abs(x[k] - y[k]).sum(0)
        v = fit(x, y, base[i])
        rolling[i] = np.where(high, v, base[i])
        vote[i] = np.where(high | (wins >= 2), v, base[i])
    error = history[TEST:] - vote
    # Each window ends one hour before its correction. Days remain separate.
    windows = np.lib.stride_tricks.sliding_window_view(error[:, :-1], 4, axis=1)
    means = windows.mean(-1)
    enabled = ((windows > 0).all(-1) | (windows < 0).all(-1)) & (abs(means) > 2) & high
    shift = np.zeros_like(vote)
    shift[:, 4:] = np.where(enabled, means, 0)
    return {"P0": base, "P4": rolling, "P6": vote, "P8": vote + 0.5 * shift, "P9": vote + beta * shift}


def audit():
    lock = read(PUBLIC / "validation.json")
    result = read(PUBLIC / "results.json")
    rows = read(PUBLIC / "runs.json")
    signature = sha256(json.dumps(lock, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if signature != result["lock"]:
        raise ValueError("wrong validation lock")
    scores = {(r["source"], r["flow"], r["seed"], r["method"]): r["scores"] for r in rows}
    # Use date counts as weights rather than indexing a copy of each day.
    draws = np.random.default_rng(0).integers(0, END - TEST, size=(2000, END - TEST))
    weights = np.array([np.bincount(d, minlength=END - TEST) for d in draws]) / (END - TEST)
    resampled = {}
    checked = 0
    largest = 0.0
    for flow in ("pickup", "dropoff"):
        history, high, labels = observed(flow, lock)
        for seed in range(42, 47):
            for source in ("ny", "chi"):
                job = f"{flow}/seed{seed}/{source}_ft"
                cal = lock["calibration"][job]
                if not cal["beta"]["adopted"]:
                    raise ValueError(f"full five-arm audit requires an adopted slope for {job}")
                pred = predictions(job, cal, signature)
                for method, values in replay(pred, history, high, cal["beta"]["slope"]).items():
                    for slot, target in labels.items():
                        gap = values - target
                        actual = [abs(gap).mean(), np.sqrt((gap * gap).mean())]
                        saved = scores[source, flow, seed, method][slot]
                        expected = np.array([saved["mae"], saved["rmse"]])
                        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0, equal_nan=False,
                                                   err_msg=f"{job} {method} {slot}")
                        largest = max(largest, float(abs(expected - actual).max()))
                        checked += 2
                        if slot == "all":
                            mae = weights @ abs(gap).mean((1, 2))
                            rmse = np.sqrt(weights @ (gap * gap).mean((1, 2)))
                            resampled.setdefault((source, method), []).append(np.column_stack((mae, rmse)))
    for pair in result["comparisons"]:
        a, b = [np.mean(resampled[pair["source"], pair[key]], axis=0) for key in ("candidate", "reference")]
        limits = np.percentile(a - b, [2.5, 97.5], axis=0)
        np.testing.assert_allclose(limits, [pair["low"], pair["high"]], atol=1e-8, rtol=0, equal_nan=False)
    print(f"Replayed {checked} scores (max discrepancy {largest:.2g}) and "
          f"{len(result['comparisons'])} paired comparisons with both intervals.")


if __name__ == "__main__":
    audit()
