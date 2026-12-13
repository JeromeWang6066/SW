"""Count-space scores and paired date bootstrap. No model or disk access."""
from __future__ import annotations

import numpy as np

from src.feedback.published_hour import weekday_rows
from .protocol import FLOWS, SEEDS, SOURCES, TEST, END

WEEKDAYS = weekday_rows(TEST // 24, END // 24)
SLICES = {"all": np.ones(END - TEST, dtype=bool), "weekday": WEEKDAYS, "weekend": ~WEEKDAYS}
METRICS = ("mae", "rmse")
CONTRASTS = (("P9", "P0"), ("P6", "P4"), ("P9", "P6"), ("P9", "P8"))
DAILY = {key for pair in CONTRASTS for key in pair}


def scores(pred, truth):
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if pred.shape != truth.shape or pred.size == 0:
        raise ValueError("an identical, nonempty set of observations is required")
    gap = pred - truth
    if not np.isfinite(gap).all():
        raise ValueError("nonfinite observations")
    return {"mae": float(np.mean(np.abs(gap))), "rmse": float(np.sqrt(np.mean(gap**2)))}


def describe(truth):
    return {"n": int(truth.size), "mean": float(truth.mean()) if truth.size else None}


def groups(truth, high):
    if high is not None:
        yield "high", (slice(None), high)
        yield "low", (slice(None), ~high)
    yield "positive", truth > 0
    yield "zero", truth == 0


def distribution(raw, scale, high):
    y = np.minimum(raw, scale)
    return dict(**describe(raw), maximum=float(raw.max()), scale=scale,
                clipped=int((raw > scale).sum()), fraction=float((raw > scale).mean()),
                groups={k: describe(y[idx]) for k, idx in groups(raw, high)})


def evaluate(pred, raw, scale, high=None, *, daily=False):
    """Identical predictions for clipped and raw labels. Daily moments are per point."""
    y = np.minimum(raw, scale)
    if y.shape != pred.shape or y.shape[0] != END - TEST:
        raise ValueError("invalid test horizon")
    out = {}
    for key, rows in SLICES.items():
        out[key] = scores(pred[rows], y[rows])
        out["raw_" + key] = scores(pred[rows], raw[rows])
    for k, idx in groups(raw, high):
        if y[idx].size:
            out[k] = scores(pred[idx], y[idx])
    if daily:
        gaps = (pred - y).reshape(-1, 24 * y.shape[1])
        out["days"] = np.stack([np.abs(gaps).mean(1), (gaps**2).mean(1)], axis=-1)
    return out


def paired(channel_metrics):
    """Input dimensions: seed, flow, (MAE, RMSE). Equal weight per flow."""
    a = np.asarray(channel_metrics, dtype=np.float64)
    if a.ndim != 3 or a.shape[1:] != (2, 2) or not np.isfinite(a).all():
        raise ValueError("paired channel scores required")
    return a.mean(axis=1)


def summary(values):
    a = np.asarray(values, dtype=np.float64)
    return dict(mean=a.mean(0).tolist(), sd=a.std(0, ddof=1).tolist() if len(a) > 1 else None)


def by_method(rows):
    """Never average across routes or across mismatched seeds."""
    buckets = {}
    for row in rows:
        group = (row["source"], row["method"])
        key = (row["seed"], row["flow"])
        values = buckets.setdefault(group, {})
        if key in values:
            raise ValueError(f"duplicate score {group} {key}")
        values[key] = row["scores"]
    results = []
    for (source, method), bucket in sorted(buckets.items()):
        seeds = (0,) if (0, "pickup") in bucket or (0, "dropoff") in bucket else SEEDS
        complete = [s for s in seeds if all((s, c) in bucket for c in FLOWS)]
        item = dict(source=source, method=method, paired_seeds=complete,
                    coverage={c: [s for s in seeds if (s, c) in bucket] for c in FLOWS})
        slots = sorted(set.union(*(set(v) for v in bucket.values())))
        tables = {}
        for slot in slots:
            table = {}
            channels = []
            for c in FLOWS:
                entries = [bucket.get((s, c), {}).get(slot) for s in seeds]
                if all(entries):
                    channels.append([[m[k] for k in METRICS] for m in entries])
                    table[c] = summary(channels[-1])
            if len(channels) == 2:
                values = paired(np.stack(channels, axis=1))
                table["avg"] = dict(**summary(values), values=values.tolist())
            tables[slot] = table
        results.append(dict(**item, scores=tables))
    return results


def bootstrap(candidate, reference, reps=2000, seed=0):
    """Arrays: seed × channel × date × (mean absolute error, mean squared error)."""
    a, b = np.asarray(candidate, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 4 or a.shape[1] != 2 or a.shape[-1] != 2:
        raise ValueError("unpaired bootstrap")
    dates = a.shape[2]
    draw = np.random.default_rng(seed).integers(0, dates, size=(reps, dates))
    def reduce(x):
        # Resample the same dates, then take roots separately per run and channel.
        v = np.take(x, draw, axis=2).mean(axis=3)
        v[..., 1] = np.sqrt(v[..., 1])
        return v.mean(axis=(0, 1))
    diffs = reduce(a) - reduce(b)
    limits = np.quantile(diffs, [.025, .975], axis=0)
    def point(x):
        v = x.mean(2)
        v[..., 1] = np.sqrt(v[..., 1])
        return v.mean(1)
    per_seed = point(a) - point(b)
    delta = per_seed.mean(0)
    if limits[0, 0] > 0:
        verdict = "变差"
    elif limits[1, 0] < 0:
        verdict = "改善" if delta[1] <= 0 else "MAE 降低，RMSE 上升"
    else:
        verdict = "无法区分"
    return dict(delta=delta.tolist(), low=limits[0].tolist(), high=limits[1].tolist(),
                by_seed=per_seed.tolist(), verdict=verdict)


def comparisons(moments):
    out = []
    for source in SOURCES:
        for a, b in CONTRASTS:
            item = dict(source=source, candidate=a, reference=b)
            try:
                arrays = [np.array([[moments[source, seed, flow, m] for flow in FLOWS]
                                    for seed in SEEDS]) for m in (a, b)]
            except KeyError:
                item["verdict"] = "覆盖不足"
            else:
                item.update(bootstrap(*arrays))
            out.append(item)
    return out
