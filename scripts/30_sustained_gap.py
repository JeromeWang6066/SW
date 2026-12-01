#!/usr/bin/env python3
"""Shift open-loop forecasts after a sustained same-sign gap.

Protocol: docs/SUSTAINED_GAP_PLAN.md. ``score-val`` never opens a test cache.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feedback.published_hour import SERIES_DAY, TEST_DAY, VAL_DAY, is_weekend  # noqa: E402
from src.feedback.sustained_gap import (  # noqa: E402
    HORIZONS,
    KAPPAS,
    REFERENCE_HORIZON,
    REFERENCE_KAPPA,
    REFERENCE_TAU,
    TAUS,
    correct_day,
    select_citywide,
    select_shock,
)

SOURCES = ("ny", "chi")
SEEDS = (42, 43, 44, 45, 46, 47, 48)
PRIMARY_VOTES = 2


def _load(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load scripts/{filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _loop():
    return _load("26_published_hour_loop.py", "published_hour_loop_gap")


def _add():
    return _load("28_add_below_gate.py", "add_below_gate_gap")


def _published_mae(path: Path, source: str, seed: int) -> float | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    for run in payload["runs"]:
        if run["source"] == source and int(run["seed"]) == seed:
            return float(run["arms"][str(PRIMARY_VOTES)]["weekday_mae"])
    return None


def _two_vote(pred, truth, eligible, scale, solve_old, loop, add, first: int, last: int) -> np.ndarray:
    return add._score_one(pred, truth, eligible, scale, solve_old, loop, first, last)["outputs"][PRIMARY_VOTES]


def _apply(baseline, truth, eligible, horizon, tau, kappa, first, last):
    out = np.array(baseline, copy=True)
    fired = 0
    base_ae = 0.0
    new_ae = 0.0
    slots = 0
    gated = int(np.asarray(eligible, dtype=bool).sum())
    for day in range(first, last):
        start = day * 24
        corrected, count, day_base, day_new = correct_day(
            baseline[start : start + 24], truth[start : start + 24], eligible, horizon, tau, kappa
        )
        out[start : start + 24] = corrected
        if is_weekend(day):
            continue
        fired += count
        base_ae += day_base
        new_ae += day_new
        slots += 24 * gated
    stats = {
        "fired": fired,
        "slots": slots,
        "base_ae": base_ae,
        "new_ae": new_ae,
        "fired_mae": base_ae / fired if fired else float("nan"),
        "new_mae": new_ae / fired if fired else float("nan"),
        "rate": fired / slots if slots else 0.0,
    }
    return out, stats


def _city_mae(values, truth, scale, loop, first, last) -> float:
    return float(loop._metrics(values, truth, scale, first, last)["weekday"]["mae"])


def _check_frozen(corrected, baseline, eligible, horizon, first, last, label, failures) -> None:
    keep = np.asarray(eligible, dtype=bool)
    sl = slice(first * 24, last * 24)
    if np.nanmax(np.abs(corrected[sl][:, ~keep] - baseline[sl][:, ~keep])) != 0.0:
        failures.append(f"{label} moved a cell below the 150 gate")
    for day in range(first, last):
        start = day * 24
        if not np.array_equal(corrected[start : start + horizon], baseline[start : start + horizon]):
            failures.append(f"{label} day {day} moved an hour inside the first window")
            return


def _pair(spec: dict[str, Any]) -> tuple[int, float, float]:
    return int(spec["horizon"]), float(spec["tau"]), float(spec["kappa"])


def _select(loop, add, v2_cache: Path, new_cache: Path) -> tuple[dict[str, Any], list[str]]:
    solve_old = loop._solve_old()
    failures: list[str] = []
    cached = {}
    for source in SOURCES:
        pred, truth, scale, eligible = loop._series(v2_cache, new_cache, source, 42, ("prefix", "train", "val"))
        if int(eligible.sum()) != 50:
            failures.append(f"{source} seed 42 gate {int(eligible.sum())}")
        baseline = _two_vote(pred, truth, eligible, scale, solve_old, loop, add, VAL_DAY, TEST_DAY)
        got = _city_mae(baseline, truth, scale, loop, VAL_DAY, TEST_DAY)
        expected = _published_mae(ROOT / "docs" / "profiles" / "add_below_gate_val.json", source, 42)
        if expected is not None and abs(got - expected) > 1e-8:
            failures.append(f"{source} seed 42 two-vote {got:.8f} != {expected:.8f}")
        cached[source] = {"truth": truth, "scale": scale, "eligible": eligible, "baseline": baseline, "mae": got}
    rows = []
    for horizon in HORIZONS:
        for tau in TAUS:
            for kappa in KAPPAS:
                row: dict[str, Any] = {"horizon": horizon, "tau": tau, "kappa": kappa}
                for source in SOURCES:
                    item = cached[source]
                    shifted, stats = _apply(item["baseline"], item["truth"], item["eligible"], horizon, tau, kappa, VAL_DAY, TEST_DAY)
                    row[source] = _city_mae(shifted, item["truth"], item["scale"], loop, VAL_DAY, TEST_DAY)
                    row[f"fired_{source}"] = int(stats["fired"])
                    row[f"rate_{source}"] = float(stats["rate"])
                    row[f"fired_base_{source}"] = None if stats["fired"] == 0 else float(stats["fired_mae"])
                    row[f"fired_new_{source}"] = None if stats["fired"] == 0 else float(stats["new_mae"])
                rows.append(row)
                print(
                    f"  H {horizon} t {tau:.0f} k {kappa:.2f}  ny {row['ny']:.4f}  chi {row['chi']:.4f}  "
                    f"fired {row['fired_ny']}/{row['fired_chi']}",
                    flush=True,
                )
    city = select_citywide(rows, cached["ny"]["mae"], cached["chi"]["mae"])
    shock = select_shock(rows, cached["ny"]["mae"], cached["chi"]["mae"])
    return {
        "baseline_seed42": {source: cached[source]["mae"] for source in SOURCES},
        "citywide": _freeze(city, "citywide"),
        "shock": _freeze(shock, "shock"),
        "grid": [{key: value for key, value in row.items() if not key.startswith("stats_")} for row in rows],
    }, failures


def _freeze(chosen: dict[str, Any] | None, name: str) -> dict[str, Any]:
    if chosen is None:
        return {
            "name": name,
            "adopted": False,
            "horizon": REFERENCE_HORIZON,
            "tau": REFERENCE_TAU,
            "kappa": REFERENCE_KAPPA,
        }
    return {
        "name": name,
        "adopted": True,
        "horizon": int(chosen["horizon"]),
        "tau": float(chosen["tau"]),
        "kappa": float(chosen["kappa"]),
    }


def _score_seeds(loop, add, v2_cache, new_cache, specs, first, last, splits, published):
    solve_old = loop._solve_old()
    runs = []
    failures: list[str] = []
    seed42: dict[str, dict[str, np.ndarray]] = {}
    for source in SOURCES:
        for seed in SEEDS:
            print(f"score {source} seed {seed} days {first}:{last}", flush=True)
            pred, truth, scale, eligible = loop._series(v2_cache, new_cache, source, seed, splits)
            if int(eligible.sum()) != 50:
                failures.append(f"{source} seed {seed} gate {int(eligible.sum())}")
            baseline = _two_vote(pred, truth, eligible, scale, solve_old, loop, add, first, last)
            got = _city_mae(baseline, truth, scale, loop, first, last)
            expected = _published_mae(published, source, seed)
            if expected is not None and abs(got - expected) > 1e-8:
                failures.append(f"{source} seed {seed} two-vote {got:.8f} != {expected:.8f}")
            record: dict[str, Any] = {
                "source": source,
                "seed": seed,
                "baseline": _metrics_record(baseline, truth, scale, loop, first, last),
            }
            bundle: dict[str, np.ndarray] = {"base": baseline, "truth": truth}
            computed: dict[tuple[int, float, float], tuple[np.ndarray, dict[str, float]]] = {}
            for spec in specs:
                key = _pair(spec)
                if key not in computed:
                    horizon, tau, kappa = key
                    shifted, stats = _apply(baseline, truth, eligible, horizon, tau, kappa, first, last)
                    _check_frozen(
                        shifted, baseline, eligible, horizon, first, last, f"{source} seed {seed} H{horizon}", failures
                    )
                    computed[key] = (
                        shifted,
                        {**_metrics_record(shifted, truth, scale, loop, first, last), **_fired_record(stats)},
                    )
                shifted, packed = computed[key]
                record[spec["name"]] = packed
                bundle[spec["name"]] = shifted
            runs.append(record)
            if seed == 42:
                seed42[source] = bundle
            printed = "  ".join(f"{spec['name']} {record[spec['name']]['weekday_mae']:.4f}" for spec in specs)
            print(f"  V2 {record['baseline']['weekday_mae']:.4f}  {printed}", flush=True)
    return runs, failures, seed42


def _metrics_record(values, truth, scale, loop, first, last) -> dict[str, float]:
    metrics = loop._metrics(values, truth, scale, first, last)
    return {
        "weekday_mae": float(metrics["weekday"]["mae"]),
        "weekday_rmse": float(metrics["weekday"]["rmse"]),
        "weekend_mae": float(metrics["weekend"]["mae"]),
        "weekday_hours": float(metrics["weekday"]["hours"]),
    }


def _fired_record(stats: dict[str, float]) -> dict[str, float]:
    return {
        "fired": float(stats["fired"]),
        "rate": float(stats["rate"]),
        "fired_base_mae": float(stats["fired_mae"]),
        "fired_new_mae": float(stats["new_mae"]),
    }


def stage_val(v2_cache: Path, new_cache: Path, out_dir: Path) -> int:
    loop = _loop()
    add = _add()
    print("select on seed 42 validation", flush=True)
    frozen, failures = _select(loop, add, v2_cache, new_cache)
    runs: list[dict[str, Any]] = []
    if not failures:
        runs, more, _ = _score_seeds(
            loop,
            add,
            v2_cache,
            new_cache,
            (frozen["citywide"], frozen["shock"]),
            VAL_DAY,
            TEST_DAY,
            ("prefix", "train", "val"),
            ROOT / "docs" / "profiles" / "add_below_gate_val.json",
        )
        failures.extend(more)
    payload = {"passed": not failures, "failures": failures, "frozen": frozen, "runs": runs}
    loop._write_json(out_dir / "sustained_gap_val.json", payload)
    if failures:
        for item in failures:
            print(item, file=sys.stderr)
        return 1
    city = frozen["citywide"]
    shock = frozen["shock"]
    print(
        f"citywide adopted {city['adopted']} H {city['horizon']} t {city['tau']} k {city['kappa']}; "
        f"shock adopted {shock['adopted']} H {shock['horizon']} t {shock['tau']} k {shock['kappa']}",
        flush=True,
    )
    print(f"wrote {out_dir / 'sustained_gap_val.json'}", flush=True)
    return 0


def _judge(diff: dict[str, dict[str, float]], rmse_ok: bool, adopted: bool) -> str:
    if not adopted:
        return "未采用"
    if diff["ny"]["high"] < 0 and diff["chi"]["high"] < 0 and rmse_ok:
        return "更好"
    if diff["ny"]["low"] > 0 or diff["chi"]["low"] > 0:
        return "更差"
    return "无法区分"


def stage_test(v2_cache: Path, new_cache: Path, out_dir: Path) -> int:
    val_path = out_dir / "sustained_gap_val.json"
    if not val_path.is_file():
        print("score-test refused: validation file is missing", file=sys.stderr)
        return 1
    val = json.loads(val_path.read_text(encoding="utf-8"))
    if not val.get("passed"):
        print("score-test refused: validation checks failed", file=sys.stderr)
        return 1
    loop = _loop()
    add = _add()
    frozen = val["frozen"]
    specs = [frozen["citywide"], frozen["shock"]]
    runs, failures, seed42 = _score_seeds(
        loop,
        add,
        v2_cache,
        new_cache,
        specs,
        TEST_DAY,
        SERIES_DAY,
        ("prefix", "train", "val", "test"),
        ROOT / "docs" / "profiles" / "add_below_gate.json",
    )
    for row in runs:
        if int(row["baseline"]["weekday_hours"]) != 1032:
            failures.append(f"{row['source']} seed {row['seed']} weekday hours {row['baseline']['weekday_hours']}")
    if failures:
        for item in failures:
            print(item, file=sys.stderr)
        return 1
    verdict = {}
    for spec in specs:
        diff = {}
        rmse_ok = True
        signs = []
        for source in SOURCES:
            diff[source] = loop._weekday_bootstrap(seed42[source][spec["name"]], seed42[source]["base"], seed42[source]["truth"], TEST_DAY, SERIES_DAY)
            row42 = next(item for item in runs if item["source"] == source and item["seed"] == 42)
            rmse_ok = rmse_ok and row42[spec["name"]]["weekday_rmse"] <= row42["baseline"]["weekday_rmse"] + 1e-12
        for source in SOURCES:
            for seed in SEEDS:
                row = next(item for item in runs if item["source"] == source and item["seed"] == seed)
                signs.append(float(np.sign(row[spec["name"]]["weekday_mae"] - row["baseline"]["weekday_mae"])))
        adopted = bool(spec["adopted"])
        verdict[spec["name"]] = {
            "adopted": adopted,
            "word": _judge(diff, rmse_ok, adopted),
            "bootstrap": diff,
            "stable": adopted and len(set(signs)) == 1 and signs[0] != 0.0,
            "signs": signs,
        }
    payload = {"passed": True, "failures": [], "frozen": frozen, "runs": runs, "verdict": verdict}
    loop._write_json(out_dir / "sustained_gap.json", payload)
    md_path = out_dir / "sustained_gap.md"
    md_path.write_text(_markdown(payload, specs), encoding="utf-8", newline="\n")
    print("  ".join(f"{spec['name']} {verdict[spec['name']]['word']}" for spec in specs), flush=True)
    print(f"wrote {md_path}", flush=True)
    return 0


def _fmt(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def _interval(diff: dict[str, float]) -> str:
    return f"{_fmt(diff['point'])} [{_fmt(diff['low'])}, {_fmt(diff['high'])}]"


def _find(runs: list[dict[str, Any]], source: str, seed: int) -> dict[str, Any]:
    return next(item for item in runs if item["source"] == source and int(item["seed"]) == seed)


def _markdown(payload: dict[str, Any], specs: list[dict[str, Any]]) -> str:
    frozen = payload["frozen"]
    runs = payload["runs"]
    verdict = payload["verdict"]
    base = frozen["baseline_seed42"]
    lines = [
        "# 连续同向差距后的水平挪动",
        "",
        "协议在打分前写在 [SUSTAINED_GAP_PLAN.md](../SUSTAINED_GAP_PLAN.md)。",
        "底线是 2 票。只在连续几个小时都偏在同一边、且平均差距超过阈值时，把下一小时挪一截。",
        "",
        f"2 票验证集：纽约 {_fmt(base['ny'])}，芝加哥 {_fmt(base['chi'])}。",
        "",
    ]
    for spec in (frozen["citywide"], frozen["shock"]):
        lines.append(
            f"{'全市' if spec['name'] == 'citywide' else '触发小时'}规则："
            f"H={spec['horizon']}，τ={_fmt(spec['tau'], 0)}，κ={_fmt(spec['kappa'], 2)}，"
            f"{'验证集留下' if spec['adopted'] else '验证集没有留下，测试数字是参照点'}。"
        )
    lines.extend(["", "## 种子 42 验证集网格", "", "| H | τ | κ | 纽约 | 芝加哥 | 纽约触发 | 芝加哥触发 | 纽约触发 MAE | 芝加哥触发 MAE |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in frozen["grid"]:
        ny_mae = "—" if row["fired_ny"] == 0 else f"{_fmt(row['fired_base_ny'])}→{_fmt(row['fired_new_ny'])}"
        chi_mae = "—" if row["fired_chi"] == 0 else f"{_fmt(row['fired_base_chi'])}→{_fmt(row['fired_new_chi'])}"
        lines.append(
            f"| {row['horizon']} | {_fmt(row['tau'], 0)} | {_fmt(row['kappa'], 2)} | {_fmt(row['ny'])} | {_fmt(row['chi'])} | "
            f"{row['fired_ny']} | {row['fired_chi']} | {ny_mae} | {chi_mae} |"
        )
    columns = []
    for spec in specs:
        if all(_pair(spec) != _pair(item) for item in columns):
            columns.append(spec)
    header = "| 任务 | 2 票 | " + " | ".join(spec["name"] for spec in columns) + " |"
    align = "|---|---:|" + "---:|" * len(columns)
    lines.extend(["", "## 工作日测试 MAE", "", header, align])
    for source in SOURCES:
        for seed in SEEDS:
            row = _find(runs, source, seed)
            cells = " | ".join(_fmt(row[spec["name"]]["weekday_mae"]) for spec in columns)
            lines.append(f"| {source} {seed} | {_fmt(row['baseline']['weekday_mae'])} | {cells} |")
    lines.extend(["", "## 触发小时", "", "| 任务 | 规则 | 次数 | 比例 | 2 票 | 挪动后 |", "|---|---|---:|---:|---:|---:|"])
    for source in SOURCES:
        for seed in SEEDS:
            row = _find(runs, source, seed)
            for spec in columns:
                arm = row[spec["name"]]
                fired_base = "—" if arm["fired"] == 0 else _fmt(arm["fired_base_mae"])
                fired_new = "—" if arm["fired"] == 0 else _fmt(arm["fired_new_mae"])
                lines.append(
                    f"| {source} {seed} | {spec['name']} | {arm['fired']:.0f} | {_fmt(arm['rate'], 3)} | {fired_base} | {fired_new} |"
                )
    lines.extend(["", "## 判定", ""])
    for spec in specs:
        item = verdict[spec["name"]]
        boot = item["bootstrap"]
        lines.append(
            f"种子 42，{spec['name']} 对 2 票：{item['word']}。"
            f"纽约 {_interval(boot['ny'])}；芝加哥 {_interval(boot['chi'])}。"
            f"十四个任务的差符号{'全部相同' if item['stable'] else '不作为稳定'}。"
        )
    lines.extend(
        [
            "",
            "## 局限",
            "",
            "参数只在种子 42 的验证集上选。没被留下的规则用参照点出数，判定写未采用。",
            "种子 42 的测试段在正式打分前被探查看过。种子 43 到 48 没有。",
            "测试段在先前的实验里已经看过。挪动使用目标日之内已经发生的实际上车量。",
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
