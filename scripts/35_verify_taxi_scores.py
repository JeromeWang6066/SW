#!/usr/bin/env python3
"""Audit published aggregates without checkpoints, CUDA, NumPy or test predictions."""
from __future__ import annotations

import hashlib
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

PUBLIC = Path(__file__).resolve().parents[1] / "docs" / "profiles" / "taxi_dual_flow"


def close(a, b):
    if not isclose(a, b, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"{a} != {b}")


def audit(root=PUBLIC):
    def load(name):
        return json.loads((root / (name + ".json")).read_text(encoding="utf-8"))

    lock, runs, report = load("validation"), load("runs"), load("results")
    sig = hashlib.sha256(json.dumps(lock, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if report["lock"] != sig or not lock["passed"] or lock["pilot"]:
        raise ValueError("wrong lock")
    if len(lock["trained"]) != 150 or len(lock["calibration"]) != 20:
        raise ValueError("wrong matrix")
    expected = set()
    for job, entry in lock["trained"].items():
        channel, repetition, key = job.split("/")
        source, method = key.split("_", 1)
        arms = [method]
        if method == "ft":
            info = lock["calibration"][job]
            if info["energy"] > 0:
                close(info["beta"]["slope"], info["cross"] / info["energy"])
            arms = [f"P{i}" for i in range(9)] + ["vote1", "vote3", "old2"]
            if info["beta"]["adopted"]:
                arms.append("P9")
        if method not in ("teacher", "scratch"):
            parent = f"{channel}/{repetition}/{source}_teacher"
            if lock["trained"][parent]["sha256"] != entry["teacher_sha256"]:
                raise ValueError(f"wrong teacher for {job}")
        for arm in arms:
            expected.add((source, arm, int(repetition[4:]), channel))
    expected.update(("dc", arm, 0, flow) for arm in ("last", "day", "zero")
                    for flow in ("pickup", "dropoff"))
    tables = {(r["source"], r["method"], r["seed"], r["flow"]): r["scores"] for r in runs}
    if set(tables) != expected or len(runs) != len(expected):
        raise ValueError("duplicate or missing row")
    for (source, method, _, flow), scores in tables.items():
        city = source if method == "teacher" else "dc"
        dataset = report["populations"][city + "/" + flow]
        if city == "dc":
            close(dataset["n"], 1440 * (207 if flow == "pickup" else 208))
        splits = [("weekday", "weekend", 43/60), ("positive", "zero", None)]
        if city == "dc":
            splits.append(("high", "low", None))
        for key, degree in (("mae", 1), ("rmse", 2)):
            for left, right, weight in splits:
                if weight is None:
                    counts = dataset["groups"]
                    close(counts[left]["n"] + counts[right]["n"], dataset["n"])
                    weight = counts[left]["n"] / dataset["n"]
                for prefix in (("", "raw_") if left == "weekday" else ("",)):
                    value = weight * scores[prefix + left][key] ** degree
                    value += (1 - weight) * scores[prefix + right][key] ** degree
                    close(scores[prefix + "all"][key] ** degree, value)

    if report["order"] != ["mae", "rmse"]:
        raise ValueError("unexpected metric order")
    methods = {(s, m) for s, m, _, _ in expected}
    if sorted((r["source"], r["method"]) for r in report["summary"]) != sorted(methods):
        raise ValueError("duplicate or missing summary")
    averages = {}
    for row in report["summary"]:
        m, s = row["method"], row["source"]
        seeds = [0] if m in ("last", "day", "zero") else list(range(42, 47))
        coverage = {c: [i for i in seeds if (s, m, i, c) in tables] for c in ("pickup", "dropoff")}
        paired = sorted(set(coverage["pickup"]).intersection(coverage["dropoff"]))
        if row["coverage"] != coverage or row["paired_seeds"] != paired:
            raise ValueError(f"incorrect coverage for {s} {m}")
        slots = {k for (source, arm, _, _), v in tables.items() if (source, arm) == (s, m) for k in v}
        if slots != set(row["scores"]):
            raise ValueError(f"missing or unexpected slice for {s} {m}")
        for slot, series in row["scores"].items():
            for j, metric in enumerate(("mae", "rmse")):
                for ch in ("pickup", "dropoff", "avg"):
                    fields = ["pickup", "dropoff"] if ch == "avg" else [ch]
                    try:
                        values = [mean(tables[s, m, i, c][slot][metric] for c in fields) for i in seeds]
                    except KeyError:
                        if ch in series:
                            raise ValueError("incomplete pair included")
                        continue
                    close(series[ch]["mean"][j], mean(values))
                    if len(values) > 1:
                        close(series[ch]["sd"][j], stdev(values))
                    if ch == "avg":
                        if len(series[ch]["values"]) != len(values):
                            raise ValueError("incorrect number of seed averages")
                        for i, value in enumerate(values):
                            close(series[ch]["values"][i][j], value)
                        if slot == "all":
                            averages[s, m, j] = values
    planned = [("P9", "P0"), ("P6", "P4"), ("P9", "P6"), ("P9", "P8")]
    actual = [(v["source"], v["candidate"], v["reference"]) for v in report["comparisons"]]
    if sorted(actual) != sorted((s, a, b) for s in ("ny", "chi") for a, b in planned):
        raise ValueError("duplicate or missing comparison")
    for pair in report["comparisons"]:
        if any((pair["source"], pair[k], 0) not in averages for k in ("candidate", "reference")):
            if "delta" in pair:
                raise ValueError("comparison contains an incomplete pair")
            continue
        for j in range(2):
            a = averages[pair["source"], pair["candidate"], j]
            b = averages[pair["source"], pair["reference"], j]
            close(pair["delta"][j], mean(a) - mean(b))
            for i in range(5):
                close(pair["by_seed"][i][j], a[i] - b[i])
    print(f"Verified {len(runs)} rows, {len(report['summary'])} summaries, "
          f"{len(report['comparisons'])} contrasts, lock {sig}")


if __name__ == "__main__":
    audit()
