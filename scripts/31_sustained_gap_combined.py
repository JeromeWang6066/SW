#!/usr/bin/env python3
"""Use a larger shift when a six-hour gap exceeds 20.

Protocol: docs/SUSTAINED_GAP_COMBINED_PLAN.md. ``score-val`` never opens a test cache.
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
    MILD_HORIZON,
    MILD_KAPPA,
    MILD_TAU,
    REFERENCE_SHOCK_KAPPA,
    SHOCK_KAPPAS,
    correct_day_combined,
    select_shock_kappa,
    shock_fired,
)

SOURCES = ("ny", "chi")
SEEDS = (42, 43, 44, 45, 46, 47, 48)


def _load(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load scripts/{filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gap():
    return _load("30_sustained_gap.py", "sustained_gap_combined_base")


def _published(path: Path, source: str, seed: int, arm: str) -> float | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    for run in payload["runs"]:
        if run["source"] == source and int(run["seed"]) == seed:
            return float(run[arm]["weekday_mae"])
    return None


def _range(baseline, truth, eligible, kappa, first, last):
    out = np.array(baseline, copy=True)
    shock_n = 0
    base_ae = 0.0
    mild_ae = 0.0
    new_ae = 0.0
    for day in range(first, last):
        start = day * 24
        corrected, count, day_base, day_mild, day_new = correct_day_combined(
            baseline[start : start + 24], truth[start : start + 24], eligible, kappa
        )
        out[start : start + 24] = corrected
        if is_weekend(day):
            continue
        shock_n += count
        base_ae += day_base
        mild_ae += day_mild
        new_ae += day_new
    return out, {
        "shock": shock_n,
        "base_mae": base_ae / shock_n if shock_n else float("nan"),
        "mild_mae": mild_ae / shock_n if shock_n else float("nan"),
        "new_mae": new_ae / shock_n if shock_n else float("nan"),
    }


def _check_pair(combined, mild, baseline, truth, eligible, first, last, label, failures) -> None:
    keep = np.asarray(eligible, dtype=bool)
    sl = slice(first * 24, last * 24)
    if np.nanmax(np.abs(combined[sl][:, ~keep] - baseline[sl][:, ~keep])) != 0.0:
        failures.append(f"{label} moved a cell below the 150 gate")
    for day in range(first, last):
        start = day * 24
        block_c = combined[start : start + 24]
        block_m = mild[start : start + 24]
        block_b = baseline[start : start + 24]
        if not np.array_equal(block_c[:MILD_HORIZON], block_b[:MILD_HORIZON]):
            failures.append(f"{label} day {day} moved an early hour")
            return
        mask = shock_fired(block_b, truth[start : start + 24], eligible)
        if np.nanmax(np.abs(block_c - block_m)[~mask]) != 0.0:
            failures.append(f"{label} day {day} changed an hour the shock rule did not fire")
            return


def _metrics(values, truth, scale, loop, first, last) -> dict[str, float]:
    metrics = loop._metrics(values, truth, scale, first, last)
    return {
        "weekday_mae": float(metrics["weekday"]["mae"]),
        "weekday_rmse": float(metrics["weekday"]["rmse"]),
        "weekend_mae": float(metrics["weekend"]["mae"]),
        "weekday_hours": float(metrics["weekday"]["hours"]),
    }


def _prepare(loop, gap, v2_cache, new_cache, source, seed, first, last, splits):
    pred, truth, scale, eligible = loop._series(v2_cache, new_cache, source, seed, splits)
    solve = loop._solve_old()
    baseline = gap._two_vote(pred, truth, eligible, scale, solve, loop, gap._add(), first, last)
    mild, _ = gap._apply(baseline, truth, eligible, MILD_HORIZON, MILD_TAU, MILD_KAPPA, first, last)
    return truth, scale, eligible, baseline, mild


def _select(loop, gap, v2_cache, new_cache) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    cached = {}
    rows = []
    for source in SOURCES:
        truth, scale, eligible, baseline, mild = _prepare(
            loop, gap, v2_cache, new_cache, source, 42, VAL_DAY, TEST_DAY, ("prefix", "train", "val")
        )
        if int(eligible.sum()) != 50:
            failures.append(f"{source} seed 42 gate {int(eligible.sum())}")
        base_mae = gap._city_mae(baseline, truth, scale, loop, VAL_DAY, TEST_DAY)
        mild_mae = gap._city_mae(mild, truth, scale, loop, VAL_DAY, TEST_DAY)
        expected_base = gap._published_mae(ROOT / "docs" / "profiles" / "add_below_gate_val.json", source, 42)
        expected_mild = _published(ROOT / "docs" / "profiles" / "sustained_gap_val.json", source, 42, "citywide")
        if expected_base is not None and abs(base_mae - expected_base) > 1e-8:
            failures.append(f"{source} seed 42 two-vote {base_mae:.8f} != {expected_base:.8f}")
        if expected_mild is not None and abs(mild_mae - expected_mild) > 1e-8:
            failures.append(f"{source} seed 42 mild {mild_mae:.8f} != {expected_mild:.8f}")
        cached[source] = {
            "truth": truth,
            "scale": scale,
            "eligible": eligible,
            "baseline": baseline,
            "mild": mild,
            "base_mae": base_mae,
            "mild_mae": mild_mae,
        }
    for kappa in SHOCK_KAPPAS:
        row: dict[str, Any] = {"kappa": kappa}
        for source in SOURCES:
            item = cached[source]
            shifted, stats = _range(item["baseline"], item["truth"], item["eligible"], kappa, VAL_DAY, TEST_DAY)
            _check_pair(
                shifted, item["mild"], item["baseline"], item["truth"], item["eligible"], VAL_DAY, TEST_DAY, f"{source} k {kappa}", failures
            )
            row[source] = gap._city_mae(shifted, item["truth"], item["scale"], loop, VAL_DAY, TEST_DAY)
            row[f"shock_{source}"] = int(stats["shock"])
            row[f"base_{source}"] = None if stats["shock"] == 0 else float(stats["base_mae"])
            row[f"mild_{source}"] = None if stats["shock"] == 0 else float(stats["mild_mae"])
            row[f"new_{source}"] = None if stats["shock"] == 0 else float(stats["new_mae"])
        rows.append(row)
        print(
            f"  k {kappa:.2f}  ny {row['ny']:.4f}  chi {row['chi']:.4f}  "
            f"shock {row['shock_ny']}/{row['shock_chi']}",
            flush=True,
        )
    chosen = select_shock_kappa(rows, cached["ny"]["mild_mae"], cached["chi"]["mild_mae"])
    frozen = {
        "adopted": chosen is not None,
        "kappa": float(chosen["kappa"]) if chosen else REFERENCE_SHOCK_KAPPA,
        "mild": {source: cached[source]["mild_mae"] for source in SOURCES},
        "baseline": {source: cached[source]["base_mae"] for source in SOURCES},
        "grid": rows,
    }
    return frozen, failures


def _score_seeds(loop, gap, v2_cache, new_cache, kappa, first, last, splits, two_vote_path, mild_path):
    runs = []
    failures: list[str] = []
    seed42: dict[str, dict[str, np.ndarray]] = {}
    for source in SOURCES:
        for seed in SEEDS:
            print(f"score {source} seed {seed}", flush=True)
            truth, scale, eligible, baseline, mild = _prepare(loop, gap, v2_cache, new_cache, source, seed, first, last, splits)
            base_mae = gap._city_mae(baseline, truth, scale, loop, first, last)
            mild_mae = gap._city_mae(mild, truth, scale, loop, first, last)
            expected_base = gap._published_mae(two_vote_path, source, seed)
            expected_mild = _published(mild_path, source, seed, "citywide")
            if expected_base is not None and abs(base_mae - expected_base) > 1e-8:
                failures.append(f"{source} seed {seed} two-vote {base_mae:.8f} != {expected_base:.8f}")
            if expected_mild is not None and abs(mild_mae - expected_mild) > 1e-8:
                failures.append(f"{source} seed {seed} mild {mild_mae:.8f} != {expected_mild:.8f}")
            combined, stats = _range(baseline, truth, eligible, kappa, first, last)
            _check_pair(combined, mild, baseline, truth, eligible, first, last, f"{source} seed {seed}", failures)
            runs.append(
                {
                    "source": source,
                    "seed": seed,
                    "baseline": _metrics(baseline, truth, scale, loop, first, last),
                    "mild": _metrics(mild, truth, scale, loop, first, last),
                    "combined": {
                        **_metrics(combined, truth, scale, loop, first, last),
                        "shock": float(stats["shock"]),
                        "shock_base_mae": None if stats["shock"] == 0 else float(stats["base_mae"]),
                        "shock_mild_mae": None if stats["shock"] == 0 else float(stats["mild_mae"]),
                        "shock_new_mae": None if stats["shock"] == 0 else float(stats["new_mae"]),
                    },
                }
            )
            if seed == 42:
                seed42[source] = {"base": baseline, "mild": mild, "combined": combined, "truth": truth}
            print(
                f"  V2 {base_mae:.4f}  mild {mild_mae:.4f}  combined {runs[-1]['combined']['weekday_mae']:.4f}",
                flush=True,
            )
    return runs, failures, seed42


def stage_val(v2_cache: Path, new_cache: Path, out_dir: Path) -> int:
    loop = _gap()._loop()
    gap = _gap()
    print("select shock kappa on seed 42 validation", flush=True)
    frozen, failures = _select(loop, gap, v2_cache, new_cache)
    runs: list[dict[str, Any]] = []
    if not failures:
        runs, more, _ = _score_seeds(
            loop,
            gap,
            v2_cache,
            new_cache,
            float(frozen["kappa"]),
            VAL_DAY,
            TEST_DAY,
            ("prefix", "train", "val"),
            ROOT / "docs" / "profiles" / "add_below_gate_val.json",
            ROOT / "docs" / "profiles" / "sustained_gap_val.json",
        )
        failures.extend(more)
    payload = {"passed": not failures, "failures": failures, "frozen": frozen, "runs": runs}
    loop._write_json(out_dir / "sustained_gap_combined_val.json", payload)
    if failures:
        for item in failures:
            print(item, file=sys.stderr)
        return 1
    print(f"adopted {frozen['adopted']} kappa {frozen['kappa']}", flush=True)
    print(f"wrote {out_dir / 'sustained_gap_combined_val.json'}", flush=True)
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
    val_path = out_dir / "sustained_gap_combined_val.json"
    if not val_path.is_file():
        print("score-test refused: validation file is missing", file=sys.stderr)
        return 1
    val = json.loads(val_path.read_text(encoding="utf-8"))
    if not val.get("passed"):
        print("score-test refused: validation checks failed", file=sys.stderr)
        return 1
    loop = _gap()._loop()
    gap = _gap()
    frozen = val["frozen"]
    runs, failures, seed42 = _score_seeds(
        loop,
        gap,
        v2_cache,
        new_cache,
        float(frozen["kappa"]),
        TEST_DAY,
        SERIES_DAY,
        ("prefix", "train", "val", "test"),
        ROOT / "docs" / "profiles" / "add_below_gate.json",
        ROOT / "docs" / "profiles" / "sustained_gap.json",
    )
    for row in runs:
        if int(row["baseline"]["weekday_hours"]) != 1032:
            failures.append(f"{row['source']} seed {row['seed']} weekday hours {row['baseline']['weekday_hours']}")
    if failures:
        for item in failures:
            print(item, file=sys.stderr)
        return 1
    diff_mild = {}
    diff_base = {}
    rmse_ok = True
    signs = []
    for source in SOURCES:
        diff_mild[source] = loop._weekday_bootstrap(seed42[source]["combined"], seed42[source]["mild"], seed42[source]["truth"], TEST_DAY, SERIES_DAY)
        diff_base[source] = loop._weekday_bootstrap(seed42[source]["combined"], seed42[source]["base"], seed42[source]["truth"], TEST_DAY, SERIES_DAY)
        row42 = next(item for item in runs if item["source"] == source and item["seed"] == 42)
        rmse_ok = rmse_ok and row42["combined"]["weekday_rmse"] <= row42["mild"]["weekday_rmse"] + 1e-12
    for source in SOURCES:
        for seed in SEEDS:
            row = next(item for item in runs if item["source"] == source and item["seed"] == seed)
            signs.append(float(np.sign(row["combined"]["weekday_mae"] - row["mild"]["weekday_mae"])))
    adopted = bool(frozen["adopted"])
    verdict = {
        "adopted": adopted,
        "word": _judge(diff_mild, rmse_ok, adopted),
        "against_mild": diff_mild,
        "against_base": diff_base,
        "stable": adopted and len(set(signs)) == 1 and signs[0] != 0.0,
        "signs": signs,
    }
    payload = {"passed": True, "failures": [], "frozen": frozen, "runs": runs, "verdict": verdict}
    loop._write_json(out_dir / "sustained_gap_combined.json", payload)
    md_path = out_dir / "sustained_gap_combined.md"
    md_path.write_text(_markdown(payload), encoding="utf-8", newline="\n")
    print(verdict["word"], flush=True)
    print(f"wrote {md_path}", flush=True)
    return 0


def _fmt(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def _interval(diff: dict[str, float]) -> str:
    return f"{_fmt(diff['point'])} [{_fmt(diff['low'])}, {_fmt(diff['high'])}]"


def _find(runs, source, seed):
    return next(item for item in runs if item["source"] == source and int(item["seed"]) == seed)


def _markdown(payload: dict[str, Any]) -> str:
    frozen = payload["frozen"]
    runs = payload["runs"]
    verdict = payload["verdict"]
    lines = [
        "# 大波动加大挪动，其余沿用 4 小时规则",
        "",
        "协议在打分前写在 [SUSTAINED_GAP_COMBINED_PLAN.md](../SUSTAINED_GAP_COMBINED_PLAN.md)。",
        "4 小时、差距大于 2、补一半保持不动。连续 6 小时且平均差距大于 20 时，改用单独选出的比例，不和前一条叠加。",
        "",
        (
            f"大波动比例 κ={_fmt(frozen['kappa'], 2)}，"
            f"{'验证集留下' if frozen['adopted'] else '验证集没有留下，测试数字是参照点'}。"
        ),
        "",
        "## 种子 42 验证集",
        "",
        f"2 票：纽约 {_fmt(frozen['baseline']['ny'])}，芝加哥 {_fmt(frozen['baseline']['chi'])}。",
        f"只用 4 小时规则：纽约 {_fmt(frozen['mild']['ny'])}，芝加哥 {_fmt(frozen['mild']['chi'])}。",
        "",
        "| κ | 纽约 | 芝加哥 | 纽约大波动 MAE | 芝加哥大波动 MAE |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in frozen["grid"]:
        ny = "—" if row["shock_ny"] == 0 else f"{_fmt(row['base_ny'])} / {_fmt(row['mild_ny'])} / {_fmt(row['new_ny'])}"
        chi = "—" if row["shock_chi"] == 0 else f"{_fmt(row['base_chi'])} / {_fmt(row['mild_chi'])} / {_fmt(row['new_chi'])}"
        lines.append(f"| {_fmt(row['kappa'], 2)} | {_fmt(row['ny'])} | {_fmt(row['chi'])} | {ny} | {chi} |")
    lines.extend(
        [
            "",
            "大波动 MAE 的三截是 2 票、只用 4 小时规则、合并。",
            "",
            "## 工作日测试 MAE",
            "",
            "| 任务 | 2 票 | 4 小时规则 | 合并 |",
            "|---|---:|---:|---:|",
        ]
    )
    for source in SOURCES:
        for seed in SEEDS:
            row = _find(runs, source, seed)
            lines.append(
                f"| {source} {seed} | {_fmt(row['baseline']['weekday_mae'])} | "
                f"{_fmt(row['mild']['weekday_mae'])} | {_fmt(row['combined']['weekday_mae'])} |"
            )
    lines.extend(["", "## 大波动小时", "", "| 任务 | 次数 | 2 票 | 4 小时规则 | 合并 |", "|---|---:|---:|---:|---:|"])
    for source in SOURCES:
        for seed in SEEDS:
            arm = _find(runs, source, seed)["combined"]
            if arm["shock"] == 0:
                lines.append(f"| {source} {seed} | 0 | — | — | — |")
            else:
                lines.append(
                    f"| {source} {seed} | {arm['shock']:.0f} | {_fmt(arm['shock_base_mae'])} | "
                    f"{_fmt(arm['shock_mild_mae'])} | {_fmt(arm['shock_new_mae'])} |"
                )
    mild = verdict["against_mild"]
    base = verdict["against_base"]
    lines.extend(
        [
            "",
            "## 判定",
            "",
            (
                f"种子 42，合并对 4 小时规则：{verdict['word']}。"
                f"纽约 {_interval(mild['ny'])}；芝加哥 {_interval(mild['chi'])}。"
                f"十四个任务的差符号{'全部相同' if verdict['stable'] else '不作为稳定'}。"
            ),
            (
                f"种子 42，合并对 2 票：纽约 {_interval(base['ny'])}；芝加哥 {_interval(base['chi'])}。"
                "这一行不改主比较。"
            ),
            "",
            "## 局限",
            "",
            "大波动比例只在种子 42 的验证集上选。没被留下时用 0.75 出数，判定写未采用。",
            "大波动小时很少。全市差得很小，不能单独写成更好。",
            "挪动使用目标日之内已经发生的实际上车量。",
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
    gap = _gap()
    v2_cache = gap._loop()._default_v2(args.v2_cache)
    if args.stage == "score-val":
        return stage_val(v2_cache, args.cache_dir, args.out_dir)
    return stage_test(v2_cache, args.cache_dir, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
