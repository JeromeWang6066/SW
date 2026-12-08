#!/usr/bin/env python3
"""Estimate a city slope on each seed's own validation fired hours.

Protocol: docs/BETA_PER_SEED_PLAN.md. Seed 42 is copied from the previous
profile. ``score-val`` never opens a test cache.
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

from src.feedback.beta_heterogeneity import fresh_city_beta  # noqa: E402
from src.feedback.published_hour import SERIES_DAY, SERIES_HOUR, TEST_DAY, TEST_HOUR, VAL_DAY  # noqa: E402
from src.feedback.tie_ma import through_origin_slope  # noqa: E402

PROTOCOL = "docs/BETA_PER_SEED_PLAN.md"
COPIED_SEED = 42
NEW_SEEDS = (43, 44, 45, 46, 47, 48)
VAL_SPLITS = ("prefix", "train", "val")
TEST_SPLITS = ("prefix", "train", "val", "test")
SOURCES = ("ny", "chi")
CHECK_SEEDS = (47, 48)
CONTRASTS = (
    ("own_vs_new", "own", "new2", "按种子对新 2 票"),
    ("own_vs_persist", "own", "persist", "按种子对保持比例"),
    ("own_vs_city", "own", "city", "按种子对分城共用"),
    ("own_vs_smaller", "own", "smaller", "按种子对只许更小"),
)
_PREV = None


def _load(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load scripts/{filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _prev():
    global _PREV
    if _PREV is None:
        _PREV = _load("33_beta_heterogeneity.py", "beta_heterogeneity_for_per_seed")
    return _PREV


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _profiles() -> tuple[Path, Path]:
    directory = ROOT / "docs" / "profiles"
    return directory / "beta_heterogeneity_val.json", directory / "beta_heterogeneity.json"


def _copied_betas(previous: dict[str, Any]) -> dict[str, Any]:
    coef = previous["coefficients"]
    packed = {"copied": True}
    for source in SOURCES:
        packed[source] = {
            "n": int(coef["n"][source]),
            "slope": float(coef["city"][source]),
            "adopted": bool(coef["city"]["adopted"]),
        }
    return packed


def _shared_scales(previous: dict[str, Any], source: str, own: dict[str, Any]) -> dict[str, float]:
    coef = previous["coefficients"]
    scales: dict[str, float] = {}
    if coef["pool_adopted"]:
        scales["persist"] = float(coef["beta"]["pool"])
    if coef["city"]["adopted"]:
        scales["city"] = float(coef["city"][source])
    if coef["smaller"]["adopted"]:
        scales["smaller"] = float(coef["smaller"][source])
    if own["adopted"]:
        scales["own"] = float(own["slope"])
    return scales


def _metrics(row: dict[str, Any]) -> dict[str, Any]:
    packed = {
        "weekday_mae": float(row["weekday_mae"]),
        "weekday_rmse": float(row["weekday_rmse"]),
        "weekend_mae": float(row["weekend_mae"]),
        "weekday_hours": float(row["weekday_hours"]),
    }
    if "fired" in row:
        packed.update(
            {
                "fired": float(row["fired"]),
                "rate": float(row["rate"]),
                "fired_base_mae": row["fired_base_mae"],
                "fired_new_mae": row["fired_new_mae"],
            }
        )
    return packed


def _copy_run(row: dict[str, Any], beta: dict[str, Any]) -> dict[str, Any]:
    city = _metrics(row["city"])
    return {
        "source": row["source"],
        "seed": int(row["seed"]),
        "copied": True,
        "beta": float(beta["slope"]),
        "beta_n": int(beta["n"]),
        "adopted": bool(beta["adopted"]),
        "new2": _metrics(row["new2"]),
        "persist": _metrics(row["persist"]),
        "city": city,
        "smaller": _metrics(row["smaller"]),
        "own": dict(city),
    }


def _slim(record: dict[str, Any], beta: dict[str, Any]) -> dict[str, Any]:
    packed: dict[str, Any] = {
        "source": record["source"],
        "seed": int(record["seed"]),
        "copied": False,
        "beta": beta["slope"],
        "beta_n": int(beta["n"]),
        "adopted": bool(beta["adopted"]),
        "new2": _metrics(record["new2"]),
    }
    for name in ("persist", "city", "smaller", "own"):
        if name in record:
            packed[name] = _metrics(record[name])
    return packed


def _zero() -> dict[str, float]:
    return {"point": 0.0, "low": 0.0, "high": 0.0}


def _copied_verdict(previous_test: dict[str, Any]) -> dict[str, Any]:
    """Seed 42 uses the published city arm, so two sentences are already on file."""
    tie = _prev()._tie()
    verdict = previous_test["verdict"]
    runs = previous_test["runs"]
    ny = _prev()._find(runs, "ny", COPIED_SEED)
    chi = _prev()._find(runs, "chi", COPIED_SEED)

    def rmse(arm: str, ref: str) -> bool:
        return bool(
            ny[arm]["weekday_rmse"] <= ny[ref]["weekday_rmse"] + 1e-12
            and chi[arm]["weekday_rmse"] <= chi[ref]["weekday_rmse"] + 1e-12
        )

    smaller = {
        "ny": verdict["city_vs_persist"]["bootstrap"]["ny"],
        "chi": _zero(),
    }
    same = {"ny": _zero(), "chi": _zero()}
    return {
        "copied": True,
        "own_vs_new": {
            "adopted": True,
            "word": verdict["city_vs_new"]["word"],
            "bootstrap": verdict["city_vs_new"]["bootstrap"],
            "copied": True,
        },
        "own_vs_persist": {
            "adopted": True,
            "word": verdict["city_vs_persist"]["word"],
            "bootstrap": verdict["city_vs_persist"]["bootstrap"],
            "copied": True,
        },
        "own_vs_city": {
            "adopted": True,
            "word": tie._judge(same, True),
            "bootstrap": same,
            "copied": True,
        },
        "own_vs_smaller": {
            "adopted": True,
            "word": tie._judge(smaller, rmse("city", "smaller")),
            "bootstrap": smaller,
            "copied": True,
        },
    }


def _judge_seed(held: dict[str, dict[str, Any]]) -> dict[str, Any]:
    tie = _prev()._tie()
    loop = tie._loop()
    adopted = all(bool(held[source]["beta"]["adopted"]) for source in SOURCES)
    verdict: dict[str, Any] = {"copied": False}
    for key, arm, ref, _label in CONTRASTS:
        ready = adopted and all(arm in held[source]["record"] and ref in held[source]["record"] for source in SOURCES)
        if not ready:
            verdict[key] = {"adopted": False, "word": "未采用", "copied": False}
            continue
        diff = {}
        rmse_ok = True
        for source in SOURCES:
            item = held[source]
            diff[source] = loop._weekday_bootstrap(
                item["arrays"][arm],
                item["arrays"][ref] if ref != "new2" else item["new2"],
                item["truth"],
                TEST_DAY,
                item["last"],
            )
            row = item["record"]
            rmse_ok = rmse_ok and row[arm]["weekday_rmse"] <= row[ref]["weekday_rmse"] + 1e-12
        verdict[key] = {
            "adopted": True,
            "word": tie._judge(diff, rmse_ok),
            "bootstrap": diff,
            "copied": False,
        }
    return verdict


def _stability(runs: list[dict[str, Any]]) -> dict[str, Any]:
    packed = {}
    for key, arm, ref, label in CONTRASTS:
        signs = []
        for source in SOURCES:
            for seed in NEW_SEEDS:
                row = _prev()._find(runs, source, seed)
                if arm not in row or ref not in row:
                    signs.append(float("nan"))
                    continue
                signs.append(float(np.sign(row[arm]["weekday_mae"] - row[ref]["weekday_mae"])))
        finite = [item for item in signs if np.isfinite(item)]
        stable = len(finite) == len(signs) and len(set(finite)) == 1 and finite[0] != 0.0
        packed[key] = {"label": label, "stable": stable, "signs": signs}
    return packed


def stage_val(v2_cache: Path, new_cache: Path, out_dir: Path) -> int:
    if "test" in VAL_SPLITS:
        raise RuntimeError("validation splits must not name the test cache")
    previous_path, _test_path = _profiles()
    if not previous_path.is_file():
        print("score-val refused: beta_heterogeneity_val.json is missing", file=sys.stderr)
        return 1
    previous = _read(previous_path)
    if not previous.get("passed"):
        print("score-val refused: the previous validation file did not pass", file=sys.stderr)
        return 1
    tie = _prev()._tie()
    loop = tie._loop()
    solve_old = loop._solve_old()
    failures: list[str] = []
    betas: dict[str, Any] = {str(COPIED_SEED): _copied_betas(previous)}
    started = time.perf_counter()
    for seed in NEW_SEEDS:
        betas[str(seed)] = {"copied": False}
        for source in SOURCES:
            print(f"val {source} seed {seed}", flush=True)
            pred, truth, scale, eligible = loop._series(v2_cache, new_cache, source, seed, VAL_SPLITS)
            _record, bundle, more = tie._build(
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
                seed,
            )
            failures.extend(more)
            _cross, _energy, level, nxt = _prev()._collect_city(
                bundle["new2"], bundle["truth"], bundle["eligible"], VAL_DAY, TEST_DAY
            )
            betas[str(seed)][source] = fresh_city_beta(through_origin_slope(level, nxt), int(level.size))
            print(f"  n {int(level.size)}  {time.perf_counter() - started:.0f}s", flush=True)
    payload = {
        "passed": not failures,
        "failures": failures,
        "protocol": PROTOCOL,
        "betas": betas,
        "shared": {
            "beta_pool": previous["coefficients"]["beta"]["pool"],
            "city": previous["coefficients"]["city"],
            "smaller": previous["coefficients"]["smaller"],
        },
    }
    out_path = out_dir / "beta_per_seed_val.json"
    _prev()._write(out_path, payload)
    if failures:
        for item in failures:
            print(item, file=sys.stderr)
        return 1
    print(f"wrote {out_path}", flush=True)
    return 0


def _score_new_seed(
    loop,
    solve_old,
    v2_cache: Path,
    new_cache: Path,
    previous_val: dict[str, Any],
    previous_runs: list[dict[str, Any]],
    betas: dict[str, Any],
    seed: int,
    failures: list[str],
) -> dict[str, dict[str, Any]]:
    tie = _prev()._tie()
    held: dict[str, dict[str, Any]] = {}
    for source in SOURCES:
        print(f"test {source} seed {seed}", flush=True)
        pred, truth, scale, eligible = loop._series(v2_cache, new_cache, source, seed, TEST_SPLITS)
        record, bundle, more = tie._build(
            pred,
            truth,
            eligible,
            scale,
            solve_old,
            loop,
            TEST_DAY,
            SERIES_DAY,
            ROOT / "docs" / "profiles" / "add_below_gate.json",
            source,
            seed,
        )
        failures.extend(more)
        if seed in CHECK_SEEDS:
            logged = _read(ROOT / "logs" / f"G1C-{source.upper()}2DC_seed{seed}.json")
            raw = loop._score_arrays()(pred[TEST_HOUR:SERIES_HOUR], truth[TEST_HOUR:SERIES_HOUR], scale)
            if abs(float(raw["mae"]) - float(logged["test"]["mae"])) > 1e-3:
                failures.append(f"{source} seed {seed} fine-tune {raw['mae']:.6f} != log {logged['test']['mae']:.6f}")
        if int(record["new2"]["weekday_hours"]) != 1032:
            failures.append(f"{source} seed {seed} weekday hours {record['new2']['weekday_hours']}")
        own = betas[str(seed)][source]
        scales = _shared_scales(previous_val, source, own)
        arrays = _prev()._attach(record, bundle, scales, TEST_DAY, SERIES_DAY, failures)
        arrays["new2"] = bundle["new2"]
        if "own" in arrays and "city" in arrays and scales.get("own") == scales.get("city"):
            if not np.array_equal(arrays["own"], arrays["city"], equal_nan=True):
                failures.append(f"{source} seed {seed} own differed from the shared city arm at an equal coefficient")
        if "own" in record and "persist" in record and int(record["own"]["fired"]) != int(record["persist"]["fired"]):
            failures.append(f"{source} seed {seed} own fired {int(record['own']['fired'])} != persist {int(record['persist']['fired'])}")
        try:
            published = _prev()._find(previous_runs, source, seed)
        except StopIteration:
            failures.append(f"{source} seed {seed} missing from the previous test profile")
            published = None
        if published is not None:
            for name in ("new2", "persist", "city", "smaller"):
                tie._close(
                    float(published[name]["weekday_mae"]),
                    float(record[name]["weekday_mae"]),
                    f"{source} seed {seed} {name}",
                    failures,
                )
        held[source] = {
            "record": record,
            "arrays": arrays,
            "new2": bundle["new2"],
            "truth": bundle["truth"],
            "last": SERIES_DAY,
            "beta": own,
        }
        print(f"  new2 {record['new2']['weekday_mae']:.4f}", flush=True)
    return held


def stage_test(v2_cache: Path, new_cache: Path, out_dir: Path) -> int:
    val_path = out_dir / "beta_per_seed_val.json"
    if not val_path.is_file():
        print("score-test refused: validation file is missing", file=sys.stderr)
        return 1
    val = _read(val_path)
    if not val.get("passed"):
        print("score-test refused: validation checks failed", file=sys.stderr)
        return 1
    _previous_val_path, previous_test_path = _profiles()
    previous_val = _read(_previous_val_path)
    previous_test = _read(previous_test_path)
    tie = _prev()._tie()
    loop = tie._loop()
    solve_old = loop._solve_old()
    failures: list[str] = []
    runs: list[dict[str, Any]] = []
    for source in SOURCES:
        row = _prev()._find(previous_test["runs"], source, COPIED_SEED)
        copied = _copy_run(row, val["betas"][str(COPIED_SEED)][source])
        if abs(copied["own"]["weekday_mae"] - copied["city"]["weekday_mae"]) > 1e-8:
            failures.append(f"{source} seed 42 own was not the published city arm")
        runs.append(copied)
    verdict = {str(COPIED_SEED): _copied_verdict(previous_test)}
    for seed in NEW_SEEDS:
        held = _score_new_seed(
            loop,
            solve_old,
            v2_cache,
            new_cache,
            previous_val,
            previous_test["runs"],
            val["betas"],
            seed,
            failures,
        )
        for source in SOURCES:
            runs.append(_slim(held[source]["record"], held[source]["beta"]))
        verdict[str(seed)] = _judge_seed(held)
    payload: dict[str, Any] = {
        "passed": not failures,
        "failures": failures,
        "protocol": PROTOCOL,
        "shared": val["shared"],
        "betas": val["betas"],
        "runs": runs,
    }
    if failures:
        _prev()._write(out_dir / "beta_per_seed.json", payload)
        for item in failures:
            print(item, file=sys.stderr)
        return 1
    payload["verdict"] = verdict
    payload["stability"] = _stability(runs)
    _prev()._write(out_dir / "beta_per_seed.json", payload)
    md_path = out_dir / "beta_per_seed.md"
    md_path.write_text(_markdown(payload), encoding="utf-8", newline="\n")
    print(f"wrote {md_path}", flush=True)
    return 0


def _mean(runs: list[dict[str, Any]], source: str, arm: str) -> float | None:
    values = []
    for seed in NEW_SEEDS:
        row = _prev()._find(runs, source, seed)
        if arm not in row:
            return None
        values.append(float(row[arm]["weekday_mae"]))
    return float(np.mean(values))


def _markdown(payload: dict[str, Any]) -> str:
    prev = _prev()
    betas = payload["betas"]
    shared = payload["shared"]
    runs = payload["runs"]
    verdict = payload["verdict"]
    stability = payload["stability"]
    lines = [
        "# 每个种子各估各城的 β",
        "",
        "协议在打分前写在 [BETA_PER_SEED_PLAN.md](../BETA_PER_SEED_PLAN.md)。",
        "种子 42 沿用上一份分城臂，没有重打。种子 43 到 48 用各自验证集上的城市系数。",
        "",
        (
            f"共用的保持比例是 {prev._fmt(shared['beta_pool'], 6)}。"
            f"分城共用是纽约 {prev._fmt(shared['city']['ny'], 6)}、芝加哥 {prev._fmt(shared['city']['chi'], 6)}。"
            f"只许更小是纽约 {prev._fmt(shared['smaller']['ny'], 6)}、芝加哥 {prev._fmt(shared['smaller']['chi'], 6)}。"
        ),
        "",
        "## 验证集系数",
        "",
        "| 种子 | 纽约 β | 纽约小时 | 芝加哥 β | 芝加哥小时 | 采用 |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for seed in (COPIED_SEED, *NEW_SEEDS):
        row = betas[str(seed)]
        adopted = "沿用" if row.get("copied") else ("是" if row["ny"]["adopted"] and row["chi"]["adopted"] else "否")
        lines.append(
            f"| {seed} | {prev._fmt(row['ny']['slope'], 6)} | {int(row['ny']['n'])} | "
            f"{prev._fmt(row['chi']['slope'], 6)} | {int(row['chi']['n'])} | {adopted} |"
        )
    lines.extend(
        [
            "",
            "## 工作日测试 MAE",
            "",
            "| 任务 | β | 新 2 票 | 保持比例 | 分城共用 | 只许更小 | 按种子 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for source in SOURCES:
        for seed in (COPIED_SEED, *NEW_SEEDS):
            row = prev._find(runs, source, seed)
            lines.append(
                f"| {source} {seed} | {prev._fmt(row['beta'], 4)} | {prev._fmt(row['new2']['weekday_mae'])} | "
                f"{prev._fmt(row['persist']['weekday_mae'])} | {prev._fmt(row['city']['weekday_mae'])} | "
                f"{prev._fmt(row['smaller']['weekday_mae'])} | {prev._mae_cell(row, 'own', 'weekday_mae')} |"
            )
        lines.append(
            f"| {source} 43–48 平均 | | {_fmt_mean(runs, source, 'new2')} | {_fmt_mean(runs, source, 'persist')} | "
            f"{_fmt_mean(runs, source, 'city')} | {_fmt_mean(runs, source, 'smaller')} | {_fmt_mean(runs, source, 'own')} |"
        )
    lines.extend(
        [
            "",
            "43–48 平均是这六个种子的算术平均，不参与判定。",
            "",
            "## 按种子减去对照",
            "",
            "差是按种子减对照。负值表示按种子更小。",
            "",
            "| 任务 | 减新 2 票 | 减保持比例 | 减分城共用 | 减只许更小 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for source in SOURCES:
        for seed in (COPIED_SEED, *NEW_SEEDS):
            row = prev._find(runs, source, seed)
            lines.append(
                f"| {source} {seed} | {_diff(row, 'new2')} | {_diff(row, 'persist')} | {_diff(row, 'city')} | {_diff(row, 'smaller')} |"
            )
    lines.extend(["", "## 判定", "", "主比较是按种子对分城共用。种子 42 的区间沿用上一份，没有重抽。", ""])
    for seed in (COPIED_SEED, *NEW_SEEDS):
        item = verdict[str(seed)]
        for key, _arm, _ref, label in CONTRASTS:
            sentence = item[key]
            if not sentence["adopted"]:
                lines.append(f"种子 {seed}，{label}：未采用。")
                continue
            boot = sentence["bootstrap"]
            copied = "沿用上一份。" if sentence.get("copied") else ""
            lines.append(
                f"种子 {seed}，{label}：{sentence['word']}。{copied}"
                f"纽约 {prev._interval(boot['ny'])}；芝加哥 {prev._interval(boot['chi'])}。"
            )
    lines.extend(["", "方向是否稳定，只看种子 43 到 48 的十二个任务。", ""])
    for key, _arm, _ref, label in CONTRASTS:
        item = stability[key]
        lines.append(f"{label}：十二个任务的差符号{'全部相同' if item['stable'] else '不完全相同'}。")
    lines.extend(
        [
            "",
            "## 周末测试 MAE",
            "",
            "不参与估计，也不参与判定。",
            "",
            "| 任务 | 新 2 票 | 保持比例 | 分城共用 | 只许更小 | 按种子 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for source in SOURCES:
        for seed in (COPIED_SEED, *NEW_SEEDS):
            row = prev._find(runs, source, seed)
            lines.append(
                f"| {source} {seed} | {prev._fmt(row['new2']['weekend_mae'])} | {prev._fmt(row['persist']['weekend_mae'])} | "
                f"{prev._fmt(row['city']['weekend_mae'])} | {prev._fmt(row['smaller']['weekend_mae'])} | "
                f"{prev._mae_cell(row, 'own', 'weekend_mae')} |"
            )
    lines.extend(
        [
            "",
            "## 局限",
            "",
            "种子 42 的系数和测试数字来自上一份，没有重打。",
            "按种子的系数只用该种子的验证集。验证集误差不参与判定。",
            "主比较是换成本次种子自己的城市系数之后，相对种子 42 的城市系数，全市工作日误差动了没有。",
            "种子 42 的测试段先前已经看过。种子 43 到 48 的这次系数是第一次进测试。",
            "",
        ]
    )
    return "\n".join(lines)


def _fmt_mean(runs: list[dict[str, Any]], source: str, arm: str) -> str:
    value = _mean(runs, source, arm)
    if value is None:
        return "—"
    return _prev()._fmt(value)


def _diff(row: dict[str, Any], ref: str) -> str:
    if "own" not in row or ref not in row:
        return "—"
    return _prev()._fmt(float(row["own"]["weekday_mae"]) - float(row[ref]["weekday_mae"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("score-val", "score-test"))
    parser.add_argument("--v2-cache", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "logs" / "clock_hour_cache")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "docs" / "profiles")
    args = parser.parse_args()
    loop = _prev()._tie()._loop()
    v2_cache = loop._default_v2(args.v2_cache)
    if args.stage == "score-val":
        return stage_val(v2_cache, args.cache_dir, args.out_dir)
    return stage_test(v2_cache, args.cache_dir, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
