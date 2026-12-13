"""The sole test entry point. All inference happens after verifying the lock."""
from __future__ import annotations

import json

import numpy as np

from .correction import daily, shifts
from .metrics import DAILY, by_method, comparisons, distribution, evaluate
from .protocol import (
    FLOWS, LOG, PUBLIC, START, TEST, END, file_hash, matrix, read, save, series,
)
from .validation import cache_array, history, verify_lock


def _prediction(job, data, device, lock):
    from .training import load_model, predict
    path = LOG / (job.key + ".test.npy")
    record = path.with_suffix(".json")
    if record.exists():
        if read(record) != {"lock": lock, "sha256": file_hash(path)}:
            raise ValueError(f"invalid cached test output {job.key}")
        return np.load(path, allow_pickle=False)
    p = predict(load_model(job, device), data, TEST, END, device)
    cache_array(path, p)
    save(record, {"lock": lock, "sha256": file_hash(path)})
    return p


def score_test(expected, device="cuda"):
    lock = verify_lock(expected)
    rows, moments, audits, populations = [], {}, {}, {}

    def append(source, seed, flow, name, data, p):
        key = f"{data.meta['city']}/{flow}"
        raw = data.truth(TEST, END, raw=True)
        high = data.high if data.meta["city"] == "dc" else None
        if key not in populations:
            populations[key] = distribution(raw, data.scale, high)
        scores = evaluate(p, raw, data.scale, high, daily=name in DAILY)
        if name in DAILY:
            moments[source, seed, flow, name] = scores.pop("days")
        rows.append(dict(source=source, seed=seed, flow=flow, method=name, scores=scores))

    for flow in FLOWS:
        data = series("dc", flow)
        for name, lag in (("zero", 0), ("last", 1), ("day", 24)):
            p = (data.truth(TEST - lag, END - lag) if lag else
                 np.zeros((END - TEST, data.meta["valid"])))
            # Seed 0 labels a single deterministic baseline, never one of the five runs.
            append("dc", 0, flow, name, data, p)

    for job in matrix():
        data = series(job.city, job.flow)
        p = _prediction(job, data, device, expected)
        if job.kind == "ft":
            fitted = lock["calibration"][job.key]
            prefix, _ = history(job, lock["trained"][job.key]["sha256"])
            arms, audit = daily(np.concatenate([prefix, p]), data.truth(START, END),
                                data.high, TEST, END)
            if not np.array_equal(p, arms["P0"]):
                raise AssertionError("fine-tune mismatch")
            extra, fired = shifts(arms["P6"], data.truth(TEST, END), data.high, fitted["beta"])
            arms.update(extra)
            audits[job.key] = dict(votes=audit, fired=fired)
        else:
            arms = {job.method: p}
        for name, values in arms.items():
            append(job.source or "dc", job.seed, job.flow, name, data, values)
        print("scored", job.key, flush=True)
    if len(rows) != 150 + 6 + 20 * 11 + sum(v["beta"]["adopted"] for v in lock["calibration"].values()):
        raise RuntimeError("test table incomplete")
    final = dict(lock=expected, order=["mae", "rmse"], populations=populations, audits=audits,
                 comparisons=comparisons(moments), summary=by_method(rows))
    for name, data in (("results", final), ("runs", rows)):
        path = PUBLIC / (name + ".json")
        # Keep each row as one JSON line inside a valid JSON document for review.
        if name == "runs":
            lines = [json.dumps(row, allow_nan=False, separators=(",", ":")) for row in data]
            path.write_text("[\n" + ",\n".join(lines) + "\n]\n", encoding="utf-8", newline="\n")
        else:
            save(path, data)
