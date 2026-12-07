#!/usr/bin/env python3
"""Score the tie rule and the moving-average shift.

Protocol: docs/TIE_MA_PLAN.md. ``score-val`` never opens a test cache.
The persistence slope is read back from the validation file at test time.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feedback.add_below_gate import PRIMARY_VOTES, VOTE_COUNTS, holdout_audit  # noqa: E402
from src.feedback.published_hour import (  # noqa: E402
    DAY_HOURS,
    SERIES_DAY,
    SERIES_HOUR,
    TEST_DAY,
    TEST_HOUR,
    VAL_DAY,
    apply_day,
    correct_range,
    fit_window,
    is_weekend,
    window_for,
)
from src.feedback.sustained_gap import correct_day  # noqa: E402
from src.feedback.tie_ma import (  # noqa: E402
    HORIZON,
    MIN_FIRED,
    TAU,
    consecutive_pairs,
    consecutive_summary,
    fired_pairs,
    pair_summary,
    persistence_adopted,
)

SOURCES = ("ny", "chi")
SEEDS = (42, 43, 44, 45, 46, 47, 48)
CHECK_SEEDS = (47, 48)
VAL_SPLITS = ("prefix", "train", "val")
TEST_SPLITS = ("prefix", "train", "val", "test")
AUDIT_KEYS = ("comparisons", "exact_tie", "tiny", "margin_win", "worse")


def _load(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load scripts/{filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _loop():
    return _load("26_published_hour_loop.py", "published_hour_loop_tie")


def _hours(days: list[int]) -> np.ndarray:
    return np.concatenate([np.arange(day * DAY_HOURS, (day + 1) * DAY_HOURS) for day in days])


def _blank_audit() -> dict[str, int]:
    return {key: 0 for key in AUDIT_KEYS}


def _add_audit(total: dict[str, int], part: dict[str, Any]) -> None:
    for key in AUDIT_KEYS:
        total[key] += int(part[key])


def _published(path: Path, source: str, seed: int) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    for run in payload["runs"]:
        if run["source"] == source and int(run["seed"]) == seed:
            return run
    return None


def _votes(pred: np.ndarray, truth: np.ndarray, candidates: np.ndarray, solve_old, first: int, last: int):
    found: dict[int, dict[str, Any]] = {}
    total = _blank_audit()
    for day in range(first, last):
        window = window_for(day, "CL")
        if len(window) != 3:
            raise RuntimeError(f"day {day} does not have three earlier days of the same class")
        audit = holdout_audit(pred[_hours(window)], truth[_hours(window)], solve_old, candidates)
        found[day] = audit
        _add_audit(total, audit)
    return found, total


def _apply_votes(
    pred: np.ndarray,
    truth: np.ndarray,
    eligible: np.ndarray,
    baseline: np.ndarray,
    votes: dict[int, dict[str, Any]],
    solve_old,
    first: int,
    last: int,
) -> dict[str, np.ndarray]:
    below = ~np.asarray(eligible, dtype=bool)
    outputs = {votes_needed: np.array(baseline, copy=True) for votes_needed in VOTE_COUNTS}
    old2 = np.array(baseline, copy=True)
    for day in range(first, last):
        leq = votes[day]["leq"]
        margin = votes[day]["margin"]
        add_fit = below & (leq >= 1)
        if not np.any(add_fit):
            continue
        window = _hours(window_for(day, "CL"))
        scale, shift, offsets = fit_window(pred[window], truth[window], add_fit, solve_old, with_hour=True)
        start = day * DAY_HOURS
        corrected = apply_day(pred[start : start + DAY_HOURS], scale, shift, offsets)
        for votes_needed in VOTE_COUNTS:
            add = below & (leq >= votes_needed)
            outputs[votes_needed][start : start + DAY_HOURS, add] = corrected[:, add]
        add_old = below & (margin >= PRIMARY_VOTES)
        old2[start : start + DAY_HOURS, add_old] = corrected[:, add_old]
    outputs["old2"] = old2
    return outputs


def _cell_totals(
    pred: np.ndarray,
    corrected: np.ndarray,
    truth: np.ndarray,
    mask_for_day,
    first: int,
    last: int,
) -> dict[str, float]:
    counts = []
    base_ae = 0.0
    corr_ae = 0.0
    points = 0
    for day in range(first, last):
        if is_weekend(day):
            continue
        add = np.asarray(mask_for_day(day), dtype=bool)
        counts.append(int(add.sum()))
        if not np.any(add):
            continue
        start = day * DAY_HOURS
        held = truth[start : start + DAY_HOURS][:, add]
        base_ae += float(np.abs(pred[start : start + DAY_HOURS][:, add] - held).sum())
        corr_ae += float(np.abs(corrected[start : start + DAY_HOURS][:, add] - held).sum())
        points += int(add.sum()) * DAY_HOURS
    return {
        "mean_cells": float(np.mean(counts) if counts else 0.0),
        "base_ae": base_ae,
        "corr_ae": corr_ae,
        "points": float(points),
    }


def _check_vote(
    corrected: np.ndarray,
    baseline: np.ndarray,
    pred: np.ndarray,
    eligible: np.ndarray,
    wins: dict[int, np.ndarray],
    votes_needed: int,
    first: int,
    last: int,
    label: str,
    failures: list[str],
) -> None:
    keep = np.asarray(eligible, dtype=bool)
    sl = slice(first * DAY_HOURS, last * DAY_HOURS)
    if not np.array_equal(corrected[sl][:, keep], baseline[sl][:, keep]):
        failures.append(f"{label} changed a volume-gated cell")
    for day in range(first, last):
        stay = (~keep) & (wins[day] < votes_needed)
        start = day * DAY_HOURS
        if not np.array_equal(corrected[start : start + DAY_HOURS][:, stay], pred[start : start + DAY_HOURS][:, stay]):
            failures.append(f"{label} day {day} changed a cell that lost the vote")
            return


def _check_shift(
    shifted: np.ndarray,
    baseline: np.ndarray,
    eligible: np.ndarray,
    first: int,
    last: int,
    label: str,
    failures: list[str],
) -> None:
    keep = np.asarray(eligible, dtype=bool)
    sl = slice(first * DAY_HOURS, last * DAY_HOURS)
    if not np.array_equal(shifted[sl][:, ~keep], baseline[sl][:, ~keep]):
        failures.append(f"{label} moved a cell below the 150 gate")
    for day in range(first, last):
        start = day * DAY_HOURS
        if not np.array_equal(shifted[start : start + HORIZON], baseline[start : start + HORIZON]):
            failures.append(f"{label} day {day} moved an hour inside the first window")
            return


def _metrics_record(values, truth, scale, loop, first: int, last: int) -> dict[str, float]:
    metrics = loop._metrics(values, truth, scale, first, last)
    return {
        "weekday_mae": float(metrics["weekday"]["mae"]),
        "weekday_rmse": float(metrics["weekday"]["rmse"]),
        "weekend_mae": float(metrics["weekend"]["mae"]),
        "weekday_hours": float(metrics["weekday"]["hours"]),
    }


def _shift_range(baseline, truth, eligible, scale: float, first: int, last: int):
    out = np.array(baseline, copy=True)
    fired = 0
    base_ae = 0.0
    new_ae = 0.0
    slots = 0
    gated = int(np.asarray(eligible, dtype=bool).sum())
    for day in range(first, last):
        start = day * DAY_HOURS
        corrected, count, day_base, day_new = correct_day(
            baseline[start : start + DAY_HOURS],
            truth[start : start + DAY_HOURS],
            eligible,
            HORIZON,
            TAU,
            scale,
        )
        out[start : start + DAY_HOURS] = corrected
        if is_weekend(day):
            continue
        fired += count
        base_ae += day_base
        new_ae += day_new
        slots += DAY_HOURS * gated
    stats = {
        "fired": fired,
        "slots": slots,
        "fired_base_mae": base_ae / fired if fired else float("nan"),
        "fired_new_mae": new_ae / fired if fired else float("nan"),
        "rate": fired / slots if slots else 0.0,
    }
    return out, stats


def _fired_record(stats: dict[str, float]) -> dict[str, float | None]:
    return {
        "fired": float(stats["fired"]),
        "rate": float(stats["rate"]),
        "fired_base_mae": _json_float(stats["fired_base_mae"]),
        "fired_new_mae": _json_float(stats["fired_new_mae"]),
    }


def _json_float(value: float) -> float | None:
    number = float(value)
    if not np.isfinite(number):
        return None
    return number


def _summary_json(summary: dict[str, float]) -> dict[str, float | int | None]:
    packed: dict[str, float | int | None] = {"n": int(summary["n"])}
    for key, value in summary.items():
        if key == "n":
            continue
        packed[key] = _json_float(value)
    return packed


def _collect_days(values, truth, eligible, first: int, last: int):
    levels: list[np.ndarray] = []
    nxt: list[np.ndarray] = []
    left: list[np.ndarray] = []
    right: list[np.ndarray] = []
    for day in range(first, last):
        if is_weekend(day):
            continue
        start = day * DAY_HOURS
        level, nxt_hour = fired_pairs(values[start : start + DAY_HOURS], truth[start : start + DAY_HOURS], eligible)
        levels.append(level)
        nxt.append(nxt_hour)
        a, b = consecutive_pairs(values[start : start + DAY_HOURS], truth[start : start + DAY_HOURS], eligible)
        left.append(a)
        right.append(b)
    return (
        np.concatenate(levels) if levels else np.zeros(0),
        np.concatenate(nxt) if nxt else np.zeros(0),
        np.concatenate(left) if left else np.zeros(0),
        np.concatenate(right) if right else np.zeros(0),
    )


def _published_cl(run: dict[str, Any]) -> float:
    base = run["baseline"]
    if isinstance(base, dict):
        return float(base["weekday_mae"])
    return float(base)


def _close(expected: float | None, got: float, label: str, failures: list[str]) -> None:
    if expected is None:
        failures.append(f"{label} has no published value")
        return
    if abs(got - expected) > 1e-8:
        failures.append(f"{label} {got:.8f} != {expected:.8f}")


def _build(pred, truth, eligible, scale, solve_old, loop, first: int, last: int, published: Path, source: str, seed: int):
    failures: list[str] = []
    if int(np.asarray(eligible, dtype=bool).sum()) != 50:
        failures.append(f"{source} seed {seed} gate {int(np.asarray(eligible).sum())}")
    baseline = correct_range(pred, truth, eligible, solve_old, "CL", first, last)
    votes, audit = _votes(pred, truth, ~np.asarray(eligible, dtype=bool), solve_old, first, last)
    outputs = _apply_votes(pred, truth, eligible, baseline, votes, solve_old, first, last)
    leq = {day: item["leq"] for day, item in votes.items()}
    margin = {day: item["margin"] for day, item in votes.items()}
    _check_vote(outputs[PRIMARY_VOTES], baseline, pred, eligible, leq, PRIMARY_VOTES, first, last, f"{source} seed {seed} new2", failures)
    _check_vote(outputs["old2"], baseline, pred, eligible, margin, PRIMARY_VOTES, first, last, f"{source} seed {seed} old2", failures)
    published_run = _published(published, source, seed)
    cl_mae = float(loop._metrics(baseline, truth, scale, first, last)["weekday"]["mae"])
    old_mae = float(loop._metrics(outputs["old2"], truth, scale, first, last)["weekday"]["mae"])
    if published_run is None:
        failures.append(f"{source} seed {seed} missing from {published.name}")
    else:
        _close(_published_cl(published_run), cl_mae, f"{source} seed {seed} CL", failures)
        _close(float(published_run["arms"]["2"]["weekday_mae"]), old_mae, f"{source} seed {seed} old two-vote", failures)
    below = ~np.asarray(eligible, dtype=bool)
    record = {
        "source": source,
        "seed": seed,
        "cl": _metrics_record(baseline, truth, scale, loop, first, last),
        "old2": {
            **_metrics_record(outputs["old2"], truth, scale, loop, first, last),
            **_cell_totals(pred, outputs["old2"], truth, lambda day: below & (margin[day] >= PRIMARY_VOTES), first, last),
        },
        "audit": audit,
        "only_new": _cell_totals(
            pred,
            outputs[PRIMARY_VOTES],
            truth,
            lambda day: below & (leq[day] >= PRIMARY_VOTES) & (margin[day] < PRIMARY_VOTES),
            first,
            last,
        ),
    }
    for votes_needed in VOTE_COUNTS:
        packed = _metrics_record(outputs[votes_needed], truth, scale, loop, first, last)
        packed.update(
            _cell_totals(pred, outputs[votes_needed], truth, lambda day, need=votes_needed: below & (leq[day] >= need), first, last)
        )
        record[f"new{votes_needed}"] = packed
    bundle = {
        "cl": baseline,
        "old2": outputs["old2"],
        "new2": outputs[PRIMARY_VOTES],
        "truth": truth,
        "eligible": np.asarray(eligible, dtype=bool),
        "scale": float(scale),
    }
    return record, bundle, failures


def _attach_shift(record, bundle, loop, beta: float | None, adopted: bool, first: int, last: int, failures: list[str]) -> dict[str, np.ndarray]:
    plain, plain_stats = _shift_range(bundle["new2"], bundle["truth"], bundle["eligible"], 1.0, first, last)
    _check_shift(plain, bundle["new2"], bundle["eligible"], first, last, f"{record['source']} seed {record['seed']} plain", failures)
    record["plain"] = {
        **_metrics_record(plain, bundle["truth"], bundle["scale"], loop, first, last),
        **_fired_record(plain_stats),
    }
    kept = {"plain": plain}
    if adopted and beta is not None:
        shifted, stats = _shift_range(bundle["new2"], bundle["truth"], bundle["eligible"], float(beta), first, last)
        _check_shift(
            shifted,
            bundle["new2"],
            bundle["eligible"],
            first,
            last,
            f"{record['source']} seed {record['seed']} persist",
            failures,
        )
        record["persist"] = {
            **_metrics_record(shifted, bundle["truth"], bundle["scale"], loop, first, last),
            **_fired_record(stats),
        }
        kept["persist"] = shifted
    return kept


def _persistence(cached: dict[str, dict[str, Any]], first: int, last: int) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    levels = []
    nxt = []
    lag_left = []
    lag_right = []
    by_source = {}
    lag = {}
    for source in SOURCES:
        bundle = cached[source]
        level, nxt_hour, left, right = _collect_days(bundle["new2"], bundle["truth"], bundle["eligible"], first, last)
        levels.append(level)
        nxt.append(nxt_hour)
        lag_left.append(left)
        lag_right.append(right)
        by_source[source] = _summary_json(pair_summary(level, nxt_hour))
        lag[source] = _summary_json(consecutive_summary(left, right))
        if int(by_source[source]["n"]) < MIN_FIRED:
            failures.append(f"{source} seed 42 fired {int(by_source[source]['n'])} < {MIN_FIRED}")
    pooled = _summary_json(pair_summary(np.concatenate(levels), np.concatenate(nxt)))
    lag_pooled = _summary_json(consecutive_summary(np.concatenate(lag_left), np.concatenate(lag_right)))
    slope = pooled["slope"]
    adopted = not failures and persistence_adopted(float("nan") if slope is None else float(slope))
    payload = {
        "horizon": HORIZON,
        "tau": TAU,
        "min_fired": MIN_FIRED,
        "adopted": bool(adopted),
        "slope": slope if adopted or not failures else None,
        "pooled": pooled,
        "cities": by_source,
        "lag1_pooled": lag_pooled,
        "lag1_cities": lag,
    }
    if failures:
        payload["adopted"] = False
        payload["slope"] = None
    return payload, failures


def _task(loop, solve_old, v2_cache, new_cache, source, seed, splits, first, last, published):
    pred, truth, scale, eligible = loop._series(v2_cache, new_cache, source, seed, splits)
    return _build(pred, truth, eligible, scale, solve_old, loop, first, last, published, source, seed)


def stage_val(v2_cache: Path, new_cache: Path, out_dir: Path) -> int:
    if "test" in VAL_SPLITS:
        raise RuntimeError("validation splits must not name the test cache")
    loop = _loop()
    solve_old = loop._solve_old()
    published = ROOT / "docs" / "profiles" / "add_below_gate_val.json"
    failures: list[str] = []
    cached: dict[str, dict[str, Any]] = {}
    records: dict[tuple[str, int], dict[str, Any]] = {}
    started = time.perf_counter()
    for source in SOURCES:
        print(f"val {source} seed 42 votes", flush=True)
        record, bundle, more = _task(loop, solve_old, v2_cache, new_cache, source, 42, VAL_SPLITS, VAL_DAY, TEST_DAY, published)
        failures.extend(more)
        cached[source] = bundle
        records[(source, 42)] = record
        print(
            f"  CL {record['cl']['weekday_mae']:.4f}  old2 {record['old2']['weekday_mae']:.4f}  "
            f"new2 {record['new2']['weekday_mae']:.4f}  {time.perf_counter() - started:.0f}s",
            flush=True,
        )
    persistence, more = _persistence(cached, VAL_DAY, TEST_DAY)
    failures.extend(more)
    beta = None if persistence["slope"] is None else float(persistence["slope"])
    adopted = bool(persistence["adopted"])
    print(
        f"persistence adopted {adopted} beta {persistence['slope']} fired {persistence['pooled']['n']}",
        flush=True,
    )
    if failures:
        payload = {
            "passed": False,
            "failures": failures,
            "protocol": "docs/TIE_MA_PLAN.md",
            "persistence": persistence,
            "runs": [records[(source, 42)] for source in SOURCES],
        }
        loop._write_json(out_dir / "tie_ma_val.json", payload)
        for item in failures:
            print(item, file=sys.stderr)
        return 1
    runs = []
    for source in SOURCES:
        for seed in SEEDS:
            if seed != 42:
                print(f"val {source} seed {seed}", flush=True)
                record, bundle, more = _task(
                    loop, solve_old, v2_cache, new_cache, source, seed, VAL_SPLITS, VAL_DAY, TEST_DAY, published
                )
                failures.extend(more)
            else:
                record = records[(source, 42)]
                bundle = cached[source]
            _attach_shift(record, bundle, loop, beta, adopted, VAL_DAY, TEST_DAY, failures)
            runs.append(record)
            plain = record["plain"]["weekday_mae"]
            print(f"  plain {plain:.4f}  {time.perf_counter() - started:.0f}s", flush=True)
    payload = {
        "passed": not failures,
        "failures": failures,
        "protocol": "docs/TIE_MA_PLAN.md",
        "persistence": persistence,
        "runs": runs,
    }
    loop._write_json(out_dir / "tie_ma_val.json", payload)
    if failures:
        for item in failures:
            print(item, file=sys.stderr)
        return 1
    print(f"wrote {out_dir / 'tie_ma_val.json'}", flush=True)
    return 0


def _judge(diff: dict[str, dict[str, float]], rmse_ok: bool, adopted: bool = True) -> str:
    if not adopted:
        return "未采用"
    if diff["ny"]["high"] < 0 and diff["chi"]["high"] < 0 and rmse_ok:
        return "更好"
    if diff["ny"]["low"] > 0 or diff["chi"]["low"] > 0:
        return "更差"
    return "无法区分"


def _stable(runs: list[dict[str, Any]], arm: str, ref: str) -> tuple[bool, list[float]]:
    signs = []
    for source in SOURCES:
        for seed in SEEDS:
            row = _find(runs, source, seed)
            signs.append(float(np.sign(row[arm]["weekday_mae"] - row[ref]["weekday_mae"])))
    return len(set(signs)) == 1 and signs[0] != 0.0, signs


def stage_test(v2_cache: Path, new_cache: Path, out_dir: Path) -> int:
    val_path = out_dir / "tie_ma_val.json"
    if not val_path.is_file():
        print("score-test refused: validation file is missing", file=sys.stderr)
        return 1
    val = json.loads(val_path.read_text(encoding="utf-8"))
    if not val.get("passed"):
        print("score-test refused: validation checks failed", file=sys.stderr)
        return 1
    persistence = val["persistence"]
    adopted = bool(persistence["adopted"])
    beta = None if persistence["slope"] is None else float(persistence["slope"])
    if adopted and beta is None:
        print("score-test refused: adopted slope is missing", file=sys.stderr)
        return 1
    loop = _loop()
    solve_old = loop._solve_old()
    published = ROOT / "docs" / "profiles" / "add_below_gate.json"
    failures: list[str] = []
    runs = []
    bundles: dict[str, dict[str, np.ndarray]] = {}
    started = time.perf_counter()
    for source in SOURCES:
        for seed in SEEDS:
            print(f"test {source} seed {seed}", flush=True)
            pred, truth, scale, eligible = loop._series(v2_cache, new_cache, source, seed, TEST_SPLITS)
            record, bundle, more = _build(
                pred, truth, eligible, scale, solve_old, loop, TEST_DAY, SERIES_DAY, published, source, seed
            )
            failures.extend(more)
            if seed in CHECK_SEEDS:
                logged = json.loads((ROOT / "logs" / f"G1C-{source.upper()}2DC_seed{seed}.json").read_text(encoding="utf-8"))
                raw = loop._score_arrays()(pred[TEST_HOUR:SERIES_HOUR], truth[TEST_HOUR:SERIES_HOUR], scale)
                if abs(float(raw["mae"]) - float(logged["test"]["mae"])) > 1e-3:
                    failures.append(f"{source} seed {seed} fine-tune {raw['mae']:.6f} != log {logged['test']['mae']:.6f}")
            if int(record["cl"]["weekday_hours"]) != 1032:
                failures.append(f"{source} seed {seed} weekday hours {record['cl']['weekday_hours']}")
            kept = _attach_shift(record, bundle, loop, beta, adopted, TEST_DAY, SERIES_DAY, failures)
            runs.append(record)
            if seed == 42:
                bundles[source] = {
                    "cl": bundle["cl"],
                    "old2": bundle["old2"],
                    "new2": bundle["new2"],
                    "truth": bundle["truth"],
                    **kept,
                }
            print(
                f"  new2 {record['new2']['weekday_mae']:.4f}  plain {record['plain']['weekday_mae']:.4f}  "
                f"{time.perf_counter() - started:.0f}s",
                flush=True,
            )
    if failures:
        for item in failures:
            print(item, file=sys.stderr)
        return 1
    specs = [
        ("new_vs_cl", "new2", "cl", True),
        ("new_vs_old", "new2", "old2", True),
        ("plain_vs_new", "plain", "new2", True),
        ("persist_vs_new", "persist", "new2", adopted),
    ]
    verdict = {}
    for name, arm, ref, arm_adopted in specs:
        if not arm_adopted:
            verdict[name] = {"adopted": False, "word": "未采用", "stable": False, "signs": []}
            continue
        diff = {}
        rmse_ok = True
        for source in SOURCES:
            diff[source] = loop._weekday_bootstrap(
                bundles[source][arm], bundles[source][ref], bundles[source]["truth"], TEST_DAY, SERIES_DAY
            )
            row = _find(runs, source, 42)
            rmse_ok = rmse_ok and row[arm]["weekday_rmse"] <= row[ref]["weekday_rmse"] + 1e-12
        stable, signs = _stable(runs, arm, ref)
        verdict[name] = {
            "adopted": True,
            "word": _judge(diff, rmse_ok),
            "bootstrap": diff,
            "stable": stable,
            "signs": signs,
        }
    payload = {
        "passed": True,
        "failures": [],
        "protocol": "docs/TIE_MA_PLAN.md",
        "persistence": persistence,
        "runs": runs,
        "verdict": verdict,
        "validation_runs": val["runs"],
    }
    loop._write_json(out_dir / "tie_ma.json", payload)
    md_path = out_dir / "tie_ma.md"
    md_path.write_text(_markdown(payload), encoding="utf-8", newline="\n")
    print("  ".join(f"{name} {item['word']}" for name, item in verdict.items()), flush=True)
    print(f"wrote {md_path}", flush=True)
    return 0


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _interval(diff: dict[str, float]) -> str:
    return f"{_fmt(diff['point'])} [{_fmt(diff['low'])}, {_fmt(diff['high'])}]"


def _find(runs: list[dict[str, Any]], source: str, seed: int) -> dict[str, Any]:
    return next(item for item in runs if item["source"] == source and int(item["seed"]) == seed)


def _markdown(payload: dict[str, Any]) -> str:
    runs = payload["runs"]
    verdict = payload["verdict"]
    persistence = payload["persistence"]
    val_runs = payload["validation_runs"]
    adopted = bool(persistence["adopted"])
    lag = persistence["lag1_pooled"]
    lines = [
        "# 相等算赢，再用滑动平均修大格",
        "",
        "协议在打分前写在 [TIE_MA_PLAN.md](../TIE_MA_PLAN.md)。",
        "留出日相等算赢。过门的 50 格在连续 4 小时同向、平均差距超过 2 辆/小时时，把这段平均加到下一小时。",
        "",
        (
            f"保持比例 β={_fmt(persistence['slope'], 6)}，"
            f"{'测试沿用这个数' if adopted else '没有采用'}。"
            f"估计用了 {int(persistence['pooled']['n'])} 个验证集触发小时。"
        ),
        (
            f"相邻小时：符号一致 {_fmt(lag['sign_agree'], 3)}，"
            f"相关 {_fmt(lag['correlation'], 3)}，"
            f"过原点斜率 {_fmt(lag['slope'], 3)}。"
        ),
        "",
        "## 留出比较",
        "",
        "次数是全部目标日上、没过门格子的留出日比较。新加入是工作日平均。",
        "",
        "| 任务 | 比较 | 恰好相等 | 改善不足 10^{-6} | 旧规则赢 | 校正更差 | 新加入 | 旧规则不放行 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for source in SOURCES:
        for seed in SEEDS:
            row = _find(runs, source, seed)
            audit = row["audit"]
            lines.append(
                f"| {source} {seed} | {audit['comparisons']} | {audit['exact_tie']} | {audit['tiny']} | "
                f"{audit['margin_win']} | {audit['worse']} | {_fmt(row['new2']['mean_cells'], 2)} | "
                f"{_fmt(row['only_new']['mean_cells'], 2)} |"
            )
    lines.extend(
        [
            "",
            "## 工作日测试 MAE",
            "",
            "| 任务 | CL | 旧 2 票 | 新 1 票 | 新 2 票 | 新 3 票 | 原样平均 | 保持比例 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for source in SOURCES:
        for seed in SEEDS:
            row = _find(runs, source, seed)
            persist = "—" if "persist" not in row else _fmt(row["persist"]["weekday_mae"])
            lines.append(
                f"| {source} {seed} | {_fmt(row['cl']['weekday_mae'])} | {_fmt(row['old2']['weekday_mae'])} | "
                f"{_fmt(row['new1']['weekday_mae'])} | {_fmt(row['new2']['weekday_mae'])} | "
                f"{_fmt(row['new3']['weekday_mae'])} | {_fmt(row['plain']['weekday_mae'])} | {persist} |"
            )
    lines.extend(
        [
            "",
            "## 只被新规则放行的格子",
            "",
            "合计是这些格子在被放行的工作日小时上的绝对误差。",
            "",
            "| 任务 | 微调 | 新 2 票 | 点数 |",
            "|---|---:|---:|---:|",
        ]
    )
    for source in SOURCES:
        for seed in SEEDS:
            added = _find(runs, source, seed)["only_new"]
            lines.append(
                f"| {source} {seed} | {_fmt(added['base_ae'], 1)} | {_fmt(added['corr_ae'], 1)} | {added['points']:.0f} |"
            )
    lines.extend(["", "## 触发小时", "", "| 任务 | 规则 | 次数 | 比例 | 挪动前 | 挪动后 |", "|---|---|---:|---:|---:|---:|"])
    for source in SOURCES:
        for seed in SEEDS:
            row = _find(runs, source, seed)
            for name, label in (("plain", "原样平均"), ("persist", "保持比例")):
                if name not in row:
                    continue
                arm = row[name]
                lines.append(
                    f"| {source} {seed} | {label} | {arm['fired']:.0f} | {_fmt(arm['rate'], 3)} | "
                    f"{_fmt(arm['fired_base_mae'])} | {_fmt(arm['fired_new_mae'])} |"
                )
    lines.extend(["", "## 验证集", "", "保持比例的验证集误差不参与判定。β 用的就是这些小时。", ""])
    lines.append("| 任务 | 新 2 票 | 原样平均 | 保持比例 |")
    lines.append("|---|---:|---:|---:|")
    for source in SOURCES:
        for seed in SEEDS:
            row = _find(val_runs, source, seed)
            persist = "—" if "persist" not in row else _fmt(row["persist"]["weekday_mae"])
            lines.append(
                f"| {source} {seed} | {_fmt(row['new2']['weekday_mae'])} | {_fmt(row['plain']['weekday_mae'])} | {persist} |"
            )
    lines.extend(["", "种子 42 的触发小时：", ""])
    lines.append("| 样本 | 小时数 | 斜率 | 相关 | 平均比例 | 平均 \\|m\\| | 平均 \\|e\\| |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    samples = [("两城合并", persistence["pooled"]), ("纽约", persistence["cities"]["ny"]), ("芝加哥", persistence["cities"]["chi"])]
    for label, sample in samples:
        lines.append(
            f"| {label} | {int(sample['n'])} | {_fmt(sample['slope'], 4)} | {_fmt(sample['correlation'], 3)} | "
            f"{_fmt(sample['mean_ratio'], 3)} | {_fmt(sample['mean_abs_x'], 2)} | {_fmt(sample['mean_abs_y'], 2)} |"
        )
    lines.extend(["", "## 判定", ""])
    sentences = [
        ("new_vs_cl", "新 2 票对 CL"),
        ("new_vs_old", "新 2 票对旧 2 票"),
        ("plain_vs_new", "原样平均对新 2 票"),
        ("persist_vs_new", "保持比例对新 2 票"),
    ]
    for key, label in sentences:
        item = verdict[key]
        if not item["adopted"]:
            lines.append(f"种子 42，{label}：未采用。")
            continue
        boot = item["bootstrap"]
        lines.append(
            f"种子 42，{label}：{item['word']}。"
            f"纽约 {_interval(boot['ny'])}；芝加哥 {_interval(boot['chi'])}。"
            f"十四个任务的差符号{'全部相同' if item['stable'] else '不完全相同'}。"
        )
    lines.extend(
        [
            "",
            "## 局限",
            "",
            "H=4、τ=2 沿用上一份全市规则，没有重搜。一半那个系数不是这一页的一支。",
            "β 在种子 42 的验证集触发小时上估计。那一支的验证集误差不参与判定。",
            "原样平均在上一份验证集网格里已经让芝加哥变差。这次仍按滑动平均打了测试。",
            "1 票和 3 票不是主比较。票数没有在验证集上重选。",
            "种子 42 的测试段在先前的挪动实验里已经看过。种子 43 到 48 没有进过那次探查。",
            "测试段在先前的实验里已经看过。留出日用目标日之前的实际上车量。滑动平均用目标日之内已经发生的实际上车量。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("score-val", "score-test"))
    parser.add_argument("--v2-cache", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "logs" / "clock_hour_cache")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs" / "profiles")
    args = parser.parse_args()
    v2_cache = _loop()._default_v2(args.v2_cache)
    if args.stage == "score-val":
        return stage_val(v2_cache, args.cache_dir, args.out_dir)
    return stage_test(v2_cache, args.cache_dir, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
