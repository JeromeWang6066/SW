"""Fixed P0–P9 ablations on one model's denormalized predictions."""
from __future__ import annotations

from importlib import import_module

import numpy as np

from src.feedback.add_below_gate import holdout_audit
from src.feedback.beta_heterogeneity import fresh_city_beta
from src.feedback.published_hour import (
    ARMS, apply_day, correct_range, fit_window, is_weekend, previous_days,
)
from src.feedback.sustained_gap import correct_day
from src.feedback.tie_ma import HORIZON, TAU, fired_pairs, through_origin_slope
from .protocol import START, TEST, VAL

# Reuse only the size-independent solver, not the pickup-specific replay checks.
ridge = import_module("scripts.19_cell_affine_v2").solve_old
VOTES = {"P6": ("leq", 2), "vote1": ("leq", 1), "vote3": ("leq", 3),
         "old2": ("margin", 2)}


def _history(day):
    days = previous_days(day, same_class=True)
    if len(days) != 3 or max(days) >= day or min(days) * 24 < START:
        raise ValueError(f"insufficient history for day {day}")
    return np.concatenate([np.arange(d * 24, d * 24 + 24) for d in days])


def daily(pred, truth, high, start, stop, *, calibration=False):
    """Arrays start at absolute hour START. Return only scored hours.

    Fixed corrections read the training window. Daily fits read uncorrected
    forecasts and observations strictly before midnight. No target-day voting.
    """
    if (pred.shape != truth.shape or pred.shape != (stop - START, len(high))
            or start < VAL or stop <= start or start % 24 or stop % 24):
        raise ValueError("bad correction range or cell mask")
    if calibration and (start, stop) != (VAL, TEST):
        raise ValueError("calibration requires validation only")
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("missing prediction or observation")
    padded = [(np.pad(a.astype(np.float64), ((START, 0), (0, 0)), constant_values=np.nan))
              for a in (pred, truth)]
    base, y = padded
    first, last = start // 24, stop // 24
    arms = {}
    for i, mode in enumerate(ARMS):
        if not calibration or mode == "CL":
            result = correct_range(base, y, high, ridge, mode, first, last)
            arms[f"P{i}"] = result[start:stop].copy()
            if not np.array_equal(arms[f"P{i}"][:, ~high], base[start:stop, ~high]):
                raise AssertionError("day correction changed below-gate cells")
    rules = {"P6": VOTES["P6"]} if calibration else VOTES
    for name in rules:
        arms[name] = arms["P4"].copy()
    audit = dict(comparisons=0, exact_tie=0, tiny=0)
    admitted = []
    for day in range(first, last):
        previous = _history(day)
        old_x, old_y = base[previous], y[previous]
        votes = holdout_audit(old_x, old_y, ridge, ~high)
        for field in audit:
            audit[field] += votes[field]
        window = slice(day * 24, day * 24 + 24)
        local = slice(day * 24 - start, day * 24 - start + 24)
        possible = (~high) & (votes["leq"] >= 1)
        params = fit_window(old_x, old_y, possible, ridge, with_hour=True)
        fitted = apply_day(base[window], *params)
        for name, (rule, count) in rules.items():
            add = (~high) & (votes[rule] >= count)
            arms[name][local, add] = fitted[:, add]
            if name == "P6":
                admitted.append(int(add.sum()))
    audit["mean_admitted"] = float(np.mean(admitted))
    return arms, audit


def calibrate(pred, truth, high):
    arms, audit = daily(pred, truth, high, VAL, TEST, calibration=True)
    h = arms["P6"]
    y = truth[VAL - START:]
    pairs = [fired_pairs(h[i:i+24], y[i:i+24], high)
             for i in range(0, len(h), 24) if not is_weekend((VAL + i) // 24)]
    m, e = (np.concatenate(items) for items in zip(*pairs))
    slope = through_origin_slope(m, e)
    result = fresh_city_beta(slope, len(m))
    if not np.isfinite(slope):
        result["slope"] = None
    return dict(beta=result, votes=audit, cross=float(m @ e), energy=float(m @ m))


def shifts(h, observed, high, beta):
    """Read the unshifted P6 history for all three rules, including at weekends."""
    fractions = {"P7": 1., "P8": .5}
    if beta["adopted"]:
        if not fresh_city_beta(beta["slope"], beta["n"])["adopted"]:
            raise ValueError("invalid adopted slope")
        fractions["P9"] = beta["slope"]
    outputs = {}
    counts = []
    for name, fraction in fractions.items():
        out = h.copy()
        total = 0
        for i in range(0, len(h), 24):
            corrected, fired, _, _ = correct_day(h[i:i+24], observed[i:i+24], high,
                                                  HORIZON, TAU, fraction)
            out[i:i+24] = corrected
            total += fired
        if (not np.array_equal(out[:, ~high], h[:, ~high])
                or not np.array_equal(out.reshape(-1, 24, len(high))[:, :HORIZON],
                                      h.reshape(-1, 24, len(high))[:, :HORIZON])):
            raise AssertionError("feedback escaped the gate or crossed midnight")
        outputs[name] = out
        counts.append(total)
    if len(set(counts)) != 1:
        raise AssertionError("feedback arms diverged in trigger times")
    return outputs, counts[0]
