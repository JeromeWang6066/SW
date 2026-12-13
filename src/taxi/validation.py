"""Export before-test histories and pin each route's validation-only slope."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .correction import calibrate
from .protocol import (
    LOG, PUBLIC, ROOT, SEEDS, SETTINGS, START, TEST, VAL, Job,
    checked_record, digest, file_hash, matrix, read, save, series,
)


def history_path(job: Job):
    return LOG / (job.key + ".history.npy")


def cache_array(path: Path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.save(f, arr, allow_pickle=False)
    temp.replace(path)


def export_val(seeds, device="cuda"):
    from .training import load_model, predict
    for job in matrix(seeds):
        record = checked_record(job)
        if job.kind != "ft":
            continue
        data = series(job.city, job.flow)
        model = load_model(job, device)
        prefix = predict(model, data, START, VAL, device)
        val = predict(model, data, VAL, TEST, device)
        err = val - data.truth(VAL, TEST)
        if (abs(np.abs(err).mean() - record["val"]["mae"]) > 1e-3
                or abs(np.sqrt(np.mean(err ** 2)) - record["val"]["rmse"]) > 1e-3):
            raise RuntimeError(f"validation replay failed {job.key}")
        target = history_path(job)
        cache_array(target, np.concatenate([prefix, val]))
        save(target.with_suffix(".json"), dict(sha256=file_hash(target), model=record["sha256"],
                                               start=START, stop=TEST))
        print(f"verified validation history {job.key}", flush=True)


def history(job, model_hash):
    path = history_path(job)
    meta = read(path.with_suffix(".json"))
    if meta != dict(sha256=file_hash(path), model=model_hash, start=START, stop=TEST):
        raise ValueError(f"invalid history {job.key}")
    return np.load(path, allow_pickle=False), meta["sha256"]


def code_hashes():
    files = ["docs/TAXI_DUAL_FLOW_PLAN.md", "scripts/19_cell_affine_v2.py",
             "src/data/dataset.py", "src/models/st_net.py", "src/models/kd.py",
             "src/taxi/protocol.py", "src/taxi/training.py", "src/taxi/validation.py",
             "src/taxi/correction.py", "src/taxi/metrics.py", "src/taxi/scoring.py",
             "src/feedback/published_hour.py",
             "src/feedback/add_below_gate.py", "src/feedback/sustained_gap.py",
             "src/feedback/tie_ma.py", "src/feedback/beta_heterogeneity.py"]
    return {name: digest((ROOT / name).read_text(encoding="utf-8").encode()) for name in files}


def signature(data):
    return digest(json.dumps(data, sort_keys=True, allow_nan=False).encode())


def lock_validation(seeds):
    pilot = tuple(seeds) == (42,)
    if not pilot and tuple(seeds) != SEEDS:
        raise ValueError("only a seed-42 pilot or the complete matrix may be locked")
    checks = read(LOG / "preflight.json")
    if not checks["passed"]:
        raise ValueError("preflight did not pass")
    records = {}
    fits = {}
    for job in matrix(seeds):
        r = checked_record(job)
        records[job.key] = {k: r[k] for k in ("sha256", "best_epoch", "val")}
        records[job.key]["teacher_sha256"] = r["identity"]["teacher_sha256"]
        if job.kind == "ft":
            data = series(job.city, job.flow)
            pred, sha = history(job, r["sha256"])
            fit = calibrate(pred, data.truth(START, TEST), data.high)
            fits[job.key] = dict(history_sha256=sha, **fit)
            print(job.key, fit["beta"], flush=True)
    lock = dict(passed=True, pilot=pilot, settings=SETTINGS, code=code_hashes(),
                environment=checks["environment"], datasets=checks["datasets"],
                legacy_val=checks["legacy_val"], trained=records, calibration=fits)
    if not pilot:
        first = read(PUBLIC / "pilot.json")
        for group in ("calibration", "trained"):
            if any(lock[group][k] != value for k, value in first[group].items()):
                raise ValueError(f"pilot changed: {group}")
    path = PUBLIC / ("pilot.json" if pilot else "validation.json")
    if path.exists() and read(path) != lock:
        raise RuntimeError(f"refusing to change existing lock {path}")
    save(path, lock)
    print("validation lock", signature(lock), flush=True)


def verify_lock(expected):
    lock = read(PUBLIC / "validation.json")
    if (signature(lock) != expected or not lock["passed"] or lock["pilot"]
            or lock["code"] != code_hashes() or len(lock["trained"]) != 150
            or len(lock["calibration"]) != 20):
        raise ValueError("invalid validation lock, matrix, or code")
    for job in matrix():
        r = checked_record(job)
        if r["sha256"] != lock["trained"][job.key]["sha256"]:
            raise ValueError(f"weights changed: {job.key}")
        if job.kind == "ft":
            _, sha = history(job, r["sha256"])
            if sha != lock["calibration"][job.key]["history_sha256"]:
                raise ValueError(f"history changed: {job.key}")
    return lock
