#!/usr/bin/env python3
"""Score city slopes and the one-sided cap against the pooled fraction.

Protocol: docs/BETA_HETEROGENEITY_PLAN.md. ``score-val`` never opens a test
cache and never reads the published test profile. Coefficients are read back
from the validation file at test time.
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

from src.feedback.beta_heterogeneity import (  # noqa: E402
    BOOT_REPS,
    BOOT_SEED,
    SHRINK_MS,
    block_slope_interval,
    city_scales,
    pooled_scale,
    shrinkage_beta,
    shrinkage_weight,
    smaller_beta,
    smaller_scales,
)
from src.feedback.published_hour import (  # noqa: E402
    DAY_HOURS,
    SERIES_DAY,
    SERIES_HOUR,
    TEST_DAY,
    TEST_HOUR,
    VAL_DAY,
    is_weekend,
)
from src.feedback.tie_ma import MIN_FIRED, fired_pairs, through_origin_slope  # noqa: E402

PROTOCOL = "docs/BETA_HETEROGENEITY_PLAN.md"
VAL_SPLITS = ("prefix", "train", "val")
TEST_SPLITS = ("prefix", "train", "val", "test")
SOURCES = ("ny", "chi")
SEEDS = (42, 43, 44, 45, 46, 47, 48)
CHECK_SEEDS = (47, 48)
SLOPE_TOL = 1e-12
DAY_SUM_TOL = 1e-9
SENTENCES = (
    ("persist_vs_new", "保持比例对新 2 票", "persist", "new2"),
    ("city_vs_new", "分城对新 2 票", "city", "new2"),
    ("smaller_vs_new", "只许更小对新 2 票", "smaller", "new2"),
    ("city_vs_persist", "分城对保持比例", "city", "persist"),
    ("smaller_vs_persist", "只许更小对保持比例", "smaller", "persist"),
)
ARM_NAMES = ("persist", "city", "smaller")
_TIE = None


def _load(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load scripts/{filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tie():
    global _TIE
    if _TIE is None:
        _TIE = _load("32_tie_ma.py", "tie_ma_for_beta")
    return _TIE


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            return None
        return number
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"cannot store {type(value)}")


def _write(path: Path, payload: dict[str, Any]) -> None:
    _tie()._loop()._write_json(path, _clean(payload))


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _find(runs: list[dict[str, Any]], source: str, seed: int) -> dict[str, Any]:
    return next(item for item in runs if item["source"] == source and int(item["seed"]) == seed)


def _collect_city(values: np.ndarray, truth: np.ndarray, eligible: np.ndarray, first: int, last: int):
    cross: list[float] = []
    energy: list[float] = []
    levels: list[np.ndarray] = []
    nxt: list[np.ndarray] = []
    for day in range(first, last):
        if is_weekend(day):
            continue
        start = day * DAY_HOURS
        level, nxt_hour = fired_pairs(
            values[start : start + DAY_HOURS],
            truth[start : start + DAY_HOURS],
            eligible,
        )
        level = np.asarray(level, dtype=np.float64)
        nxt_hour = np.asarray(nxt_hour, dtype=np.float64)
        cross.append(float(np.dot(level, nxt_hour)))
        energy.append(float(np.dot(level, level)))
        levels.append(level)
        nxt.append(nxt_hour)
    left = np.concatenate(levels) if levels else np.zeros(0, dtype=np.float64)
    right = np.concatenate(nxt) if nxt else np.zeros(0, dtype=np.float64)
    return np.asarray(cross, dtype=np.float64), np.asarray(energy, dtype=np.float64), left, right


def _metrics_only(row: dict[str, Any]) -> dict[str, float]:
    return {
        "weekday_mae": float(row["weekday_mae"]),
        "weekday_rmse": float(row["weekday_rmse"]),
        "weekend_mae": float(row["weekend_mae"]),
        "weekday_hours": float(row["weekday_hours"]),
    }


def _arm_fields(row: dict[str, Any]) -> dict[str, Any]:
    packed = _metrics_only(row)
    packed.update(
        {
            "fired": float(row["fired"]),
            "rate": float(row["rate"]),
            "fired_base_mae": row["fired_base_mae"],
            "fired_new_mae": row["fired_new_mae"],
        }
    )
    return packed


def _slim(record: dict[str, Any]) -> dict[str, Any]:
    packed: dict[str, Any] = {
        "source": record["source"],
        "seed": int(record["seed"]),
        "new2": _metrics_only(record["new2"]),
    }
    for name in ARM_NAMES:
        if name in record:
            packed[name] = _arm_fields(record[name])
    return packed


def _scales_for(source: str, coef: dict[str, Any]) -> dict[str, float]:
    scales: dict[str, float] = {}
    if coef["pool_adopted"]:
        scales["persist"] = float(coef["beta"]["pool"])
    if coef["city"]["adopted"]:
        scales["city"] = float(coef["city"][source])
    if coef["smaller"]["adopted"]:
        scales["smaller"] = float(coef["smaller"][source])
    return scales


def _ready(coef: dict[str, Any], arm: str) -> bool:
    if arm == "new2":
        return True
    if arm == "persist":
        return bool(coef["pool_adopted"])
    return bool(coef[arm]["adopted"])


def _estimate(cached: dict[str, dict[str, Any]], published: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    collected = {}
    for source in SOURCES:
        bundle = cached[source]
        collected[source] = _collect_city(bundle["new2"], bundle["truth"], bundle["eligible"], VAL_DAY, TEST_DAY)
    ny_cross, ny_energy, ny_level, ny_next = collected["ny"]
    chi_cross, chi_energy, chi_level, chi_next = collected["chi"]
    beta_ny = through_origin_slope(ny_level, ny_next)
    beta_chi = through_origin_slope(chi_level, chi_next)
    beta_pool = through_origin_slope(
        np.concatenate([ny_level, chi_level]),
        np.concatenate([ny_next, chi_next]),
    )
    counts = {"ny": int(ny_level.size), "chi": int(chi_level.size), "pool": int(ny_level.size + chi_level.size)}
    betas = {"ny": float(beta_ny), "chi": float(beta_chi), "pool": float(beta_pool)}
    persistence = published["persistence"]
    expected = {
        "ny": persistence["cities"]["ny"],
        "chi": persistence["cities"]["chi"],
        "pool": persistence["pooled"],
    }
    for key, row in expected.items():
        if counts[key] != int(row["n"]):
            failures.append(f"{key} n {counts[key]} != {int(row['n'])}")
        slope = betas[key]
        published_slope = float(row["slope"])
        if not np.isfinite(slope) or abs(slope - published_slope) > SLOPE_TOL:
            failures.append(f"{key} slope {slope!r} != {published_slope!r}")
    for source in SOURCES:
        if counts[source] < MIN_FIRED:
            failures.append(f"{source} seed 42 fired {counts[source]} < {MIN_FIRED}")
    interval = block_slope_interval(ny_cross, ny_energy, chi_cross, chi_energy, n_rep=BOOT_REPS, seed=BOOT_SEED)
    if not interval["finite"]:
        failures.append("a bootstrap replicate was not finite")
    else:
        official = {
            "beta_ny": betas["ny"],
            "beta_chi": betas["chi"],
            "beta_pool": betas["pool"],
            "delta": betas["ny"] - betas["chi"],
        }
        gap = 0.0
        for name, value in official.items():
            got = float(interval[name]["point"])
            if not np.isfinite(got):
                failures.append(f"{name} day-sum slope is not finite")
                gap = float("inf")
                break
            gap = max(gap, abs(got - value))
        if gap > DAY_SUM_TOL:
            failures.append(f"day-sum slope differs from the concatenated slope by {gap:.3e}")
        elif np.isfinite(gap):
            for name, value in official.items():
                interval[name]["point"] = float(value)
    pool = pooled_scale(betas["pool"])
    city = city_scales(betas["ny"], betas["chi"])
    smaller = smaller_scales(betas["ny"], betas["chi"], betas["pool"])
    shrinkage: dict[str, dict[str, dict[str, float]]] = {}
    for strength in SHRINK_MS:
        shrinkage[str(strength)] = {}
        for source in SOURCES:
            count = counts[source]
            shrinkage[str(strength)][source] = {
                "n": count,
                "m": int(strength),
                "weight": shrinkage_weight(count, strength),
                "beta": shrinkage_beta(betas[source], betas["pool"], count, strength),
            }
    coefficients = {
        "n": counts,
        "beta": betas,
        "bootstrap": interval,
        "pool_adopted": pool is not None,
        "city": {
            "ny": betas["ny"],
            "chi": betas["chi"],
            "adopted": city is not None,
        },
        "smaller": {
            "ny": smaller_beta(betas["ny"], betas["pool"]),
            "chi": smaller_beta(betas["chi"], betas["pool"]),
            "adopted": smaller is not None,
        },
        "shrinkage": shrinkage,
        "empty_days": {
            "ny": int(np.count_nonzero(ny_energy == 0.0)),
            "chi": int(np.count_nonzero(chi_energy == 0.0)),
        },
    }
    if pool is None:
        failures.append("pooled slope was not adopted")
    return coefficients, failures


def _attach(
    record: dict[str, Any],
    bundle: dict[str, Any],
    scales: dict[str, float],
    first: int,
    last: int,
    failures: list[str],
) -> dict[str, np.ndarray]:
    tie = _tie()
    loop = tie._loop()
    arrays: dict[str, np.ndarray] = {}
    label = f"{record['source']} seed {record['seed']}"
    for name, scale in scales.items():
        shifted, stats = tie._shift_range(bundle["new2"], bundle["truth"], bundle["eligible"], float(scale), first, last)
        tie._check_shift(shifted, bundle["new2"], bundle["eligible"], first, last, f"{label} {name}", failures)
        record[name] = {
            **tie._metrics_record(shifted, bundle["truth"], bundle["scale"], loop, first, last),
            **tie._fired_record(stats),
        }
        arrays[name] = shifted
    if "persist" in arrays and "smaller" in arrays and scales["persist"] == scales["smaller"]:
        if not np.array_equal(arrays["persist"], arrays["smaller"], equal_nan=True):
            failures.append(f"{label} smaller differed from persist at an equal coefficient")
    if "persist" in record:
        fired = int(record["persist"]["fired"])
        for name in ("city", "smaller"):
            if name in record and int(record[name]["fired"]) != fired:
                failures.append(f"{label} {name} fired {int(record[name]['fired'])} != persist {fired}")
    return arrays


def _compare_control(record: dict[str, Any], published_runs: list[dict[str, Any]], failures: list[str]) -> None:
    tie = _tie()
    source = str(record["source"])
    seed = int(record["seed"])
    label = f"{source} seed {seed}"
    try:
        row = _find(published_runs, source, seed)
    except StopIteration:
        failures.append(f"{label} missing from the published profile")
        return
    tie._close(float(row["new2"]["weekday_mae"]), float(record["new2"]["weekday_mae"]), f"{label} new2", failures)
    if "persist" not in record:
        failures.append(f"{label} persist missing")
        return
    tie._close(float(row["persist"]["weekday_mae"]), float(record["persist"]["weekday_mae"]), f"{label} persist", failures)
    expected = int(row["persist"]["fired"])
    for name in ARM_NAMES:
        if name not in record:
            continue
        got = int(record[name]["fired"])
        if got != expected:
            failures.append(f"{label} {name} fired {got} != {expected}")


def _score_seeds(
    loop,
    solve_old,
    v2_cache: Path,
    new_cache: Path,
    splits: tuple[str, ...],
    first: int,
    last: int,
    published_add: Path,
    published_runs: list[dict[str, Any]],
    coef: dict[str, Any],
    cached: dict[str, dict[str, Any]],
    records: dict[tuple[str, int], dict[str, Any]],
    failures: list[str],
    *,
    test: bool,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    tie = _tie()
    runs: list[dict[str, Any]] = []
    bundles: dict[str, dict[str, np.ndarray]] = {}
    started = time.perf_counter()
    for source in SOURCES:
        for seed in SEEDS:
            print(f"{'test' if test else 'val'} {source} seed {seed}", flush=True)
            if (source, seed) in records:
                record = records[(source, seed)]
                bundle = cached[source]
                pred = truth = scale = None
            else:
                pred, truth, scale, eligible = loop._series(v2_cache, new_cache, source, seed, splits)
                record, bundle, more = tie._build(
                    pred, truth, eligible, scale, solve_old, loop, first, last, published_add, source, seed
                )
                failures.extend(more)
            if test and seed in CHECK_SEEDS:
                if pred is None:
                    pred, truth, scale, _eligible = loop._series(v2_cache, new_cache, source, seed, splits)
                logged = _read(ROOT / "logs" / f"G1C-{source.upper()}2DC_seed{seed}.json")
                raw = loop._score_arrays()(pred[TEST_HOUR:SERIES_HOUR], truth[TEST_HOUR:SERIES_HOUR], scale)
                if abs(float(raw["mae"]) - float(logged["test"]["mae"])) > 1e-3:
                    failures.append(f"{source} seed {seed} fine-tune {raw['mae']:.6f} != log {logged['test']['mae']:.6f}")
            if test and int(record["new2"]["weekday_hours"]) != 1032:
                failures.append(f"{source} seed {seed} weekday hours {record['new2']['weekday_hours']}")
            arrays = _attach(record, bundle, _scales_for(source, coef), first, last, failures)
            _compare_control(record, published_runs, failures)
            runs.append(_slim(record))
            if seed == 42:
                bundles[source] = {"new2": bundle["new2"], "truth": bundle["truth"], **arrays}
            print(
                f"  new2 {record['new2']['weekday_mae']:.4f}  {time.perf_counter() - started:.0f}s",
                flush=True,
            )
    return runs, bundles


def _verdict(runs: list[dict[str, Any]], bundles: dict[str, dict[str, np.ndarray]], coef: dict[str, Any]) -> dict[str, Any]:
    tie = _tie()
    loop = tie._loop()
    verdict = {}
    for key, _label, arm, ref in SENTENCES:
        adopted = _ready(coef, arm) and _ready(coef, ref)
        if not adopted:
            verdict[key] = {"adopted": False, "word": "未采用", "stable": False, "signs": []}
            continue
        diff = {}
        rmse_ok = True
        for source in SOURCES:
            diff[source] = loop._weekday_bootstrap(
                bundles[source][arm],
                bundles[source][ref],
                bundles[source]["truth"],
                TEST_DAY,
                SERIES_DAY,
            )
            row = _find(runs, source, 42)
            rmse_ok = rmse_ok and row[arm]["weekday_rmse"] <= row[ref]["weekday_rmse"] + 1e-12
        stable, signs = tie._stable(runs, arm, ref)
        verdict[key] = {
            "adopted": True,
            "word": tie._judge(diff, rmse_ok),
            "bootstrap": diff,
            "stable": stable,
            "signs": signs,
        }
    return verdict


def stage_val(v2_cache: Path, new_cache: Path, out_dir: Path) -> int:
    if "test" in VAL_SPLITS:
        raise RuntimeError("validation splits must not name the test cache")
    published_path = ROOT / "docs" / "profiles" / "tie_ma_val.json"
    if not published_path.is_file():
        print("score-val refused: tie_ma_val.json is missing", file=sys.stderr)
        return 1
    published = _read(published_path)
    tie = _tie()
    loop = tie._loop()
    solve_old = loop._solve_old()
    failures: list[str] = []
    cached: dict[str, dict[str, Any]] = {}
    records: dict[tuple[str, int], dict[str, Any]] = {}
    for source in SOURCES:
        print(f"val {source} seed 42", flush=True)
        pred, truth, scale, eligible = loop._series(v2_cache, new_cache, source, 42, VAL_SPLITS)
        record, bundle, more = tie._build(
            pred,
            truth,
            eligible,
            scale,
            solve_old,
            loop,
            VAL_DAY,
            TEST_DAY,
            ROOT / "docs" / "profiles" / "add_below_gate_val.json",
            source,
            42,
        )
        failures.extend(more)
        cached[source] = bundle
        records[(source, 42)] = record
    coefficients, more = _estimate(cached, published)
    failures.extend(more)
    out_path = out_dir / "beta_heterogeneity_val.json"
    if failures:
        _write(
            out_path,
            {"passed": False, "failures": failures, "protocol": PROTOCOL, "coefficients": coefficients, "runs": []},
        )
        for item in failures:
            print(item, file=sys.stderr)
        print(f"wrote {out_path}", flush=True)
        return 1
    runs, _bundles = _score_seeds(
        loop,
        solve_old,
        v2_cache,
        new_cache,
        VAL_SPLITS,
        VAL_DAY,
        TEST_DAY,
        ROOT / "docs" / "profiles" / "add_below_gate_val.json",
        published["runs"],
        coefficients,
        cached,
        records,
        failures,
        test=False,
    )
    payload = {
        "passed": not failures,
        "failures": failures,
        "protocol": PROTOCOL,
        "coefficients": coefficients,
        "runs": runs,
    }
    _write(out_path, payload)
    if failures:
        for item in failures:
            print(item, file=sys.stderr)
        print(f"wrote {out_path}", flush=True)
        return 1
    print(f"heterogeneity {coefficients['bootstrap']['word']}", flush=True)
    print(f"wrote {out_path}", flush=True)
    return 0


def stage_test(v2_cache: Path, new_cache: Path, out_dir: Path) -> int:
    val_path = out_dir / "beta_heterogeneity_val.json"
    if not val_path.is_file():
        print("score-test refused: validation file is missing", file=sys.stderr)
        return 1
    val = _read(val_path)
    if not val.get("passed"):
        print("score-test refused: validation checks failed", file=sys.stderr)
        return 1
    published = _read(ROOT / "docs" / "profiles" / "tie_ma.json")
    coefficients = val["coefficients"]
    tie = _tie()
    loop = tie._loop()
    solve_old = loop._solve_old()
    failures: list[str] = []
    runs, bundles = _score_seeds(
        loop,
        solve_old,
        v2_cache,
        new_cache,
        TEST_SPLITS,
        TEST_DAY,
        SERIES_DAY,
        ROOT / "docs" / "profiles" / "add_below_gate.json",
        published["runs"],
        coefficients,
        {},
        {},
        failures,
        test=True,
    )
    payload: dict[str, Any] = {
        "passed": not failures,
        "failures": failures,
        "protocol": PROTOCOL,
        "coefficients": coefficients,
        "runs": runs,
        "validation_runs": val["runs"],
    }
    if failures:
        _write(out_dir / "beta_heterogeneity.json", payload)
        for item in failures:
            print(item, file=sys.stderr)
        return 1
    payload["verdict"] = _verdict(runs, bundles, coefficients)
    _write(out_dir / "beta_heterogeneity.json", payload)
    md_path = out_dir / "beta_heterogeneity.md"
    md_path.write_text(_markdown(payload), encoding="utf-8", newline="\n")
    print("  ".join(f"{key} {item['word']}" for key, item in payload["verdict"].items()), flush=True)
    print(f"wrote {md_path}", flush=True)
    return 0


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _interval(diff: dict[str, float], digits: int = 4) -> str:
    return f"{_fmt(diff['point'], digits)} [{_fmt(diff['low'], digits)}, {_fmt(diff['high'], digits)}]"


def _city_name(source: str) -> str:
    return {"ny": "纽约", "chi": "芝加哥"}[source]


def _mae_cell(row: dict[str, Any], name: str, field: str) -> str:
    arm = row.get(name)
    if not isinstance(arm, dict) or field not in arm:
        return "—"
    return _fmt(arm[field])


def _markdown(payload: dict[str, Any]) -> str:
    coef = payload["coefficients"]
    boot = coef["bootstrap"]
    runs = payload["runs"]
    val_runs = payload["validation_runs"]
    verdict = payload["verdict"]
    lines = [
        "# β 的异质性、分城与只许更小",
        "",
        "协议在打分前写在 [BETA_HETEROGENEITY_PLAN.md](../BETA_HETEROGENEITY_PLAN.md)。",
        "兜底闸门没有做。收缩只写系数，不打测试。",
        "",
        (
            f"种子 42 验证集，纽约减芝加哥 {_interval(boot['delta'], 6)}。"
            f"{boot['word']}。"
            "这一句只描述验证集，不决定哪一支被采用。"
        ),
        (
            f"验证集工作日纽约 {boot['days']['ny']} 天、芝加哥 {boot['days']['chi']} 天，"
            f"按天重抽 {boot['reps']} 次，种子 {boot['seed']}。"
            f"其中没有触发的工作日，纽约 {coef['empty_days']['ny']} 天、芝加哥 {coef['empty_days']['chi']} 天，仍留在抽样框里。"
        ),
        "",
        "## 斜率与区间",
        "",
        "| 量 | 点估计 | 2.5% | 97.5% |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (
        ("beta_ny", "纽约"),
        ("beta_chi", "芝加哥"),
        ("beta_pool", "合并"),
        ("delta", "纽约减芝加哥"),
    ):
        row = boot[key]
        lines.append(f"| {label} | {_fmt(row['point'], 6)} | {_fmt(row['low'], 6)} | {_fmt(row['high'], 6)} |")
    lines.extend(
        [
            "",
            "## 收缩系数",
            "",
            "这三个 m 不打测试，也不参与判定。",
            "",
            "| m | 城市 | 小时数 | 权重 | 系数 |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for strength in SHRINK_MS:
        block = coef["shrinkage"][str(strength)]
        for source in SOURCES:
            row = block[source]
            lines.append(
                f"| {strength} | {_city_name(source)} | {int(row['n'])} | {_fmt(row['weight'], 4)} | {_fmt(row['beta'], 4)} |"
            )
    lines.extend(
        [
            "",
            "## 打分用的系数",
            "",
            "| 臂 | 纽约 | 芝加哥 | 采用 |",
            "|---|---:|---:|---|",
            (
                f"| 保持比例 | {_fmt(coef['beta']['pool'], 6)} | {_fmt(coef['beta']['pool'], 6)} | "
                f"{'是' if coef['pool_adopted'] else '否'} |"
            ),
            (
                f"| 分城 | {_fmt(coef['city']['ny'], 6)} | {_fmt(coef['city']['chi'], 6)} | "
                f"{'是' if coef['city']['adopted'] else '否'} |"
            ),
            (
                f"| 只许更小 | {_fmt(coef['smaller']['ny'], 6)} | {_fmt(coef['smaller']['chi'], 6)} | "
                f"{'是' if coef['smaller']['adopted'] else '否'} |"
            ),
            "",
        ]
    )
    if coef["smaller"]["ny"] == coef["beta"]["pool"]:
        lines.append("纽约的只许更小等于保持比例，这一城两支逐位相同。")
    if coef["smaller"]["chi"] == coef["city"]["chi"] and coef["smaller"]["chi"] != coef["beta"]["pool"]:
        lines.append("芝加哥的只许更小用城市自己的斜率。")
    lines.extend(["", "## 工作日测试 MAE", "", "| 任务 | 新 2 票 | 保持比例 | 分城 | 只许更小 |", "|---|---:|---:|---:|---:|"])
    for source in SOURCES:
        for seed in SEEDS:
            row = _find(runs, source, seed)
            lines.append(
                f"| {source} {seed} | {_mae_cell(row, 'new2', 'weekday_mae')} | {_mae_cell(row, 'persist', 'weekday_mae')} | "
                f"{_mae_cell(row, 'city', 'weekday_mae')} | {_mae_cell(row, 'smaller', 'weekday_mae')} |"
            )
    lines.extend(
        [
            "",
            "## 周末测试 MAE",
            "",
            "不参与估计，也不参与判定。",
            "",
            "| 任务 | 新 2 票 | 保持比例 | 分城 | 只许更小 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for source in SOURCES:
        for seed in SEEDS:
            row = _find(runs, source, seed)
            lines.append(
                f"| {source} {seed} | {_mae_cell(row, 'new2', 'weekend_mae')} | {_mae_cell(row, 'persist', 'weekend_mae')} | "
                f"{_mae_cell(row, 'city', 'weekend_mae')} | {_mae_cell(row, 'smaller', 'weekend_mae')} |"
            )
    lines.extend(
        [
            "",
            "## 触发小时",
            "",
            "三支的门相同，次数相同。挪动前后的误差不参与判定。",
            "",
            "| 任务 | 规则 | 次数 | 比例 | 挪动前 | 挪动后 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    labels = (("persist", "保持比例"), ("city", "分城"), ("smaller", "只许更小"))
    for source in SOURCES:
        for seed in SEEDS:
            row = _find(runs, source, seed)
            for name, label in labels:
                if name not in row:
                    continue
                arm = row[name]
                lines.append(
                    f"| {source} {seed} | {label} | {arm['fired']:.0f} | {_fmt(arm['rate'], 3)} | "
                    f"{_fmt(arm['fired_base_mae'])} | {_fmt(arm['fired_new_mae'])} |"
                )
    lines.extend(
        [
            "",
            "## 验证集工作日 MAE",
            "",
            "不参与判定。系数用的是种子 42 的这些触发小时。",
            "",
            "| 任务 | 新 2 票 | 保持比例 | 分城 | 只许更小 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for source in SOURCES:
        for seed in SEEDS:
            row = _find(val_runs, source, seed)
            lines.append(
                f"| {source} {seed} | {_mae_cell(row, 'new2', 'weekday_mae')} | {_mae_cell(row, 'persist', 'weekday_mae')} | "
                f"{_mae_cell(row, 'city', 'weekday_mae')} | {_mae_cell(row, 'smaller', 'weekday_mae')} |"
            )
    lines.extend(["", "## 判定", "", "主比较是保持比例对新 2 票。其余四句是事先写定的追加对照。", ""])
    for key, label, _arm, _ref in SENTENCES:
        item = verdict[key]
        if not item["adopted"]:
            lines.append(f"种子 42，{label}：未采用。")
            continue
        diff = item["bootstrap"]
        lines.append(
            f"种子 42，{label}：{item['word']}。"
            f"纽约 {_interval(diff['ny'])}；芝加哥 {_interval(diff['chi'])}。"
            f"十四个任务的差符号{'全部相同' if item['stable'] else '不完全相同'}。"
        )
    lines.extend(
        [
            "",
            "## 局限",
            "",
            "兜底闸门没有做。收缩的三个系数只报告，没有打测试。",
            "β 在种子 42 的验证集触发小时上估计。验证集误差不参与判定。",
            "分城把纽约往上推、把芝加哥往下收。只许更小只保留往下的那一步。",
            "过原点斜率对的是触发小时上的平方误差。判定用的是全市工作日 MAE。",
            "两座源城只能诊断异质性，不能验证池化策略。种子 42 的测试段在先前的挪动实验里已经看过。",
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
    loop = _tie()._loop()
    v2_cache = loop._default_v2(args.v2_cache)
    if args.stage == "score-val":
        return stage_val(v2_cache, args.cache_dir, args.out_dir)
    return stage_test(v2_cache, args.cache_dir, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
