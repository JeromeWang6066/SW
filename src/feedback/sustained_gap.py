"""Shift the next hour when recent residuals all lie on one side.

The rule is docs/SUSTAINED_GAP_PLAN.md. The window stays inside the day and
reads the open-loop forecast, not the already shifted values.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.feedback.published_hour import DAY_HOURS

HORIZONS = (3, 4, 6)
TAUS = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0)
KAPPAS = (0.25, 0.5, 1.0)
REFERENCE_HORIZON = 6
REFERENCE_TAU = 10.0
REFERENCE_KAPPA = 0.5
MIN_FIRED = 200
SELECT_TOL = 1e-12


def correct_day(
    historical: np.ndarray,
    truth: np.ndarray,
    eligible: np.ndarray,
    horizon: int,
    tau: float,
    kappa: float,
) -> tuple[np.ndarray, int, float, float]:
    """Return the day, fired count, and absolute error before and after on fired hours."""
    hist = np.asarray(historical, dtype=np.float64)
    observed = np.asarray(truth, dtype=np.float64)
    keep = np.asarray(eligible, dtype=bool)
    _check(hist, observed, keep, horizon, tau, kappa)
    out = np.array(hist, copy=True)
    fired = 0
    base_ae = 0.0
    new_ae = 0.0
    for hour in range(int(horizon), DAY_HOURS):
        window = observed[hour - int(horizon) : hour] - hist[hour - int(horizon) : hour]
        signs = np.sign(window)
        consistent = np.all(signs == signs[:1], axis=0) & np.all(signs != 0.0, axis=0)
        center = window.mean(axis=0)
        gate = keep & consistent & (np.abs(center) > float(tau))
        shift = float(kappa) * center
        out[hour, gate] = hist[hour, gate] + shift[gate]
        fired += int(gate.sum())
        if np.any(gate):
            gap = observed[hour, gate] - hist[hour, gate]
            base_ae += float(np.abs(gap).sum())
            new_ae += float(np.abs(gap - shift[gate]).sum())
    return out, fired, base_ae, new_ae


def _check(hist: np.ndarray, observed: np.ndarray, keep: np.ndarray, horizon: int, tau: float, kappa: float) -> None:
    if hist.shape != observed.shape or hist.ndim != 2 or hist.shape[0] != DAY_HOURS:
        raise ValueError("a day must be 24 hours by cells")
    if keep.shape != (hist.shape[1],):
        raise ValueError("one eligible flag per cell")
    if not 1 <= int(horizon) < DAY_HOURS:
        raise ValueError("horizon must leave at least one later hour")
    if float(tau) < 0.0 or float(kappa) < 0.0:
        raise ValueError("tau and kappa must be non-negative")


def _kept(rows: list[dict[str, Any]], baseline_ny: float, baseline_chi: float) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if float(row["ny"]) <= float(baseline_ny) + SELECT_TOL and float(row["chi"]) <= float(baseline_chi) + SELECT_TOL
    ]


def _rank_conservative(row: dict[str, Any]) -> tuple[float, float, float]:
    return (-float(row["tau"]), -float(row["horizon"]), float(row["kappa"]))


def select_citywide(rows: list[dict[str, Any]], baseline_ny: float, baseline_chi: float) -> dict[str, Any] | None:
    """Lowest mean citywide MAE. Ties prefer a rarer, shorter shift."""
    kept = _kept(rows, baseline_ny, baseline_chi)
    if not kept:
        return None
    return min(kept, key=lambda row: ((float(row["ny"]) + float(row["chi"])) / 2.0, *_rank_conservative(row)))


def select_shock(rows: list[dict[str, Any]], baseline_ny: float, baseline_chi: float) -> dict[str, Any] | None:
    """Largest average drop on fired hours, among settings that fire often enough."""
    kept = []
    for row in _kept(rows, baseline_ny, baseline_chi):
        if int(row["fired_ny"]) < MIN_FIRED or int(row["fired_chi"]) < MIN_FIRED:
            continue
        drop_ny = float(row["fired_base_ny"]) - float(row["fired_new_ny"])
        drop_chi = float(row["fired_base_chi"]) - float(row["fired_new_chi"])
        kept.append({**row, "drop": (drop_ny + drop_chi) / 2.0})
    if not kept:
        return None
    return min(kept, key=lambda row: (-float(row["drop"]), *_rank_conservative(row)))


MILD_HORIZON = 4
MILD_TAU = 2.0
MILD_KAPPA = 0.5
SHOCK_HORIZON = 6
SHOCK_TAU = 20.0
SHOCK_KAPPAS = (0.5, 0.75, 1.0, 1.25)
REFERENCE_SHOCK_KAPPA = 0.75


def _gate(observed: np.ndarray, hist: np.ndarray, hour: int, horizon: int, tau: float, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    window = observed[hour - horizon : hour] - hist[hour - horizon : hour]
    signs = np.sign(window)
    consistent = np.all(signs == signs[:1], axis=0) & np.all(signs != 0.0, axis=0)
    center = window.mean(axis=0)
    return keep & consistent & (np.abs(center) > tau), center


def correct_day_combined(
    historical: np.ndarray,
    truth: np.ndarray,
    eligible: np.ndarray,
    shock_kappa: float,
) -> tuple[np.ndarray, int, float, float, float]:
    """Mild rule, overridden by the 6-hour shock rule.

    Returns the day, shock-hour count, open-loop absolute error on those hours,
    mild-only absolute error, and combined absolute error.
    """
    hist = np.asarray(historical, dtype=np.float64)
    observed = np.asarray(truth, dtype=np.float64)
    keep = np.asarray(eligible, dtype=bool)
    _check(hist, observed, keep, SHOCK_HORIZON, SHOCK_TAU, shock_kappa)
    out = np.array(hist, copy=True)
    shock_n = 0
    base_ae = 0.0
    mild_ae = 0.0
    new_ae = 0.0
    for hour in range(MILD_HORIZON, DAY_HOURS):
        shock = np.zeros(hist.shape[1], dtype=bool)
        center_shock = np.zeros(hist.shape[1], dtype=np.float64)
        if hour >= SHOCK_HORIZON:
            shock, center_shock = _gate(observed, hist, hour, SHOCK_HORIZON, SHOCK_TAU, keep)
        mild_raw, center_mild = _gate(observed, hist, hour, MILD_HORIZON, MILD_TAU, keep)
        mild = mild_raw & ~shock
        shift = np.zeros(hist.shape[1], dtype=np.float64)
        shift[shock] = float(shock_kappa) * center_shock[shock]
        shift[mild] = MILD_KAPPA * center_mild[mild]
        moved = shock | mild
        out[hour, moved] = hist[hour, moved] + shift[moved]
        shock_n += int(shock.sum())
        if np.any(shock):
            gap = observed[hour, shock] - hist[hour, shock]
            mild_shift = np.zeros(int(shock.sum()), dtype=np.float64)
            use_mild = mild_raw[shock]
            mild_shift[use_mild] = MILD_KAPPA * center_mild[shock][use_mild]
            base_ae += float(np.abs(gap).sum())
            mild_ae += float(np.abs(gap - mild_shift).sum())
            new_ae += float(np.abs(gap - shift[shock]).sum())
    return out, shock_n, base_ae, mild_ae, new_ae


def shock_fired(historical: np.ndarray, truth: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """Hours where the 6-hour rule fires. Earlier hours stay false."""
    hist = np.asarray(historical, dtype=np.float64)
    observed = np.asarray(truth, dtype=np.float64)
    keep = np.asarray(eligible, dtype=bool)
    mask = np.zeros(hist.shape, dtype=bool)
    for hour in range(SHOCK_HORIZON, DAY_HOURS):
        shock, _ = _gate(observed, hist, hour, SHOCK_HORIZON, SHOCK_TAU, keep)
        mask[hour] = shock
    return mask


def select_shock_kappa(rows: list[dict[str, Any]], mild_ny: float, mild_chi: float) -> dict[str, Any] | None:
    """Lowest mean weekday MAE among shock gains that do not raise either city above the mild rule."""
    kept = _kept(rows, mild_ny, mild_chi)
    if not kept:
        return None
    return min(kept, key=lambda row: ((float(row["ny"]) + float(row["chi"])) / 2.0, float(row["kappa"])))
