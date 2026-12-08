"""City slopes, a one-sided cap, and a day-block interval for their gap.

Shrinkage weights are reported from the same validation pairs and are not a
scored arm. There is no fallback gate. See docs/BETA_HETEROGENEITY_PLAN.md.
"""

from __future__ import annotations

import numpy as np

from src.feedback.tie_ma import persistence_adopted

SHRINK_MS = (1000, 2000, 4000)
BOOT_REPS = 2000
BOOT_SEED = 0
SOURCES = ("ny", "chi")


def shrinkage_weight(n_c: float, m: float) -> float:
    """Hour-count weight. Empty strength and an empty city is undefined."""
    total = float(n_c) + float(m)
    if not np.isfinite(total) or total == 0.0:
        return float("nan")
    return float(n_c) / total


def shrinkage_beta(beta_c: float, beta_pool: float, n_c: float, m: float) -> float:
    """Fixed-weight pull of a city slope toward the pooled slope. Not scored."""
    weight = shrinkage_weight(n_c, m)
    city = float(beta_c)
    pool = float(beta_pool)
    if not np.isfinite(weight) or not np.isfinite(city) or not np.isfinite(pool):
        return float("nan")
    return float(weight * city + (1.0 - weight) * pool)


def fresh_city_beta(slope: float, n: int, min_fired: int = 200) -> dict[str, object]:
    """One city's slope on one seed. Too few hours, or a slope outside (0, 1], is not used."""
    count = int(n)
    value = float(slope)
    adopted = count >= int(min_fired) and persistence_adopted(value)
    return {"n": count, "slope": value, "adopted": bool(adopted)}


def smaller_beta(beta_c: float, beta_pool: float) -> float:
    """City slope capped so it cannot exceed the pooled slope."""
    city = float(beta_c)
    pool = float(beta_pool)
    if not np.isfinite(city) or not np.isfinite(pool):
        return float("nan")
    return float(min(city, pool))


def slope_from_sums(cross: float, energy: float) -> float:
    """Through-origin slope from Σ m·e and Σ m². Zero energy is undefined."""
    scale = float(energy)
    if not np.isfinite(scale) or scale == 0.0 or not np.isfinite(float(cross)):
        return float("nan")
    slope = float(cross) / scale
    if not np.isfinite(slope):
        return float("nan")
    return slope


def pooled_scale(beta_pool: float) -> float | None:
    """The published fraction, or nothing when it fails the same admission rule."""
    beta = float(beta_pool)
    if not persistence_adopted(beta):
        return None
    return beta


def city_scales(beta_ny: float, beta_chi: float) -> dict[str, float] | None:
    """Per-city slopes. One city outside (0, 1] drops the whole arm."""
    scales = {"ny": float(beta_ny), "chi": float(beta_chi)}
    if not all(persistence_adopted(value) for value in scales.values()):
        return None
    return scales


def smaller_scales(beta_ny: float, beta_chi: float, beta_pool: float) -> dict[str, float] | None:
    """min(city, pool) on each city. One city outside (0, 1] drops the whole arm."""
    scales = {
        "ny": smaller_beta(beta_ny, beta_pool),
        "chi": smaller_beta(beta_chi, beta_pool),
    }
    if not all(persistence_adopted(value) for value in scales.values()):
        return None
    return scales


def heterogeneity_word(low: float, high: float) -> str:
    """Validation sentence for Δ. An endpoint on zero counts as containing zero."""
    left = float(low)
    right = float(high)
    if not np.isfinite(left) or not np.isfinite(right) or left > right:
        raise ValueError("interval is not a finite range")
    if left <= 0.0 <= right:
        return "无法区分"
    return "两城保持比例不同"


def _slopes(cross: np.ndarray, energy: np.ndarray) -> np.ndarray:
    out = np.full(cross.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(energy) & (energy != 0.0) & np.isfinite(cross)
    out[ok] = cross[ok] / energy[ok]
    out[~np.isfinite(out)] = np.nan
    return out


def _band(samples: np.ndarray) -> tuple[float, float]:
    if not np.isfinite(samples).all():
        return float("nan"), float("nan")
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def block_slope_interval(
    ny_cross: np.ndarray,
    ny_energy: np.ndarray,
    chi_cross: np.ndarray,
    chi_energy: np.ndarray,
    *,
    n_rep: int = BOOT_REPS,
    seed: int = BOOT_SEED,
) -> dict[str, object]:
    """Percentile interval from resampling days, each city on its own.

    ``ny_cross`` and ``ny_energy`` are one validation weekday per row. The
    point is the slope of those rows summed, not the mean of the replicates.
    New York's draws are taken first, then Chicago's, from ``Generator(seed)``.
    A non-finite replicate leaves the bands empty instead of being dropped.
    """
    ny_c = np.asarray(ny_cross, dtype=np.float64).reshape(-1)
    ny_e = np.asarray(ny_energy, dtype=np.float64).reshape(-1)
    chi_c = np.asarray(chi_cross, dtype=np.float64).reshape(-1)
    chi_e = np.asarray(chi_energy, dtype=np.float64).reshape(-1)
    if ny_c.shape != ny_e.shape or chi_c.shape != chi_e.shape:
        raise ValueError("each day needs a cross product and an energy")
    if ny_c.size == 0 or chi_c.size == 0:
        raise ValueError("each city needs at least one day")
    if int(n_rep) < 1:
        raise ValueError("bootstrap needs at least one replicate")
    point_ny = slope_from_sums(float(ny_c.sum()), float(ny_e.sum()))
    point_chi = slope_from_sums(float(chi_c.sum()), float(chi_e.sum()))
    point_pool = slope_from_sums(float(ny_c.sum() + chi_c.sum()), float(ny_e.sum() + chi_e.sum()))
    rng = np.random.default_rng(int(seed))
    ny_index = rng.integers(0, ny_c.size, size=(int(n_rep), ny_c.size))
    chi_index = rng.integers(0, chi_c.size, size=(int(n_rep), chi_c.size))
    ny_cross_b = ny_c[ny_index].sum(axis=1)
    ny_energy_b = ny_e[ny_index].sum(axis=1)
    chi_cross_b = chi_c[chi_index].sum(axis=1)
    chi_energy_b = chi_e[chi_index].sum(axis=1)
    beta_ny = _slopes(ny_cross_b, ny_energy_b)
    beta_chi = _slopes(chi_cross_b, chi_energy_b)
    beta_pool = _slopes(ny_cross_b + chi_cross_b, ny_energy_b + chi_energy_b)
    delta = beta_ny - beta_chi
    finite = bool(np.isfinite(beta_ny).all() and np.isfinite(beta_chi).all() and np.isfinite(beta_pool).all())
    bands = {
        "beta_ny": _band(beta_ny),
        "beta_chi": _band(beta_chi),
        "beta_pool": _band(beta_pool),
        "delta": _band(delta),
    }
    points = {
        "beta_ny": point_ny,
        "beta_chi": point_chi,
        "beta_pool": point_pool,
        "delta": point_ny - point_chi if np.isfinite(point_ny) and np.isfinite(point_chi) else float("nan"),
    }
    packed: dict[str, object] = {
        "reps": int(n_rep),
        "seed": int(seed),
        "days": {"ny": int(ny_c.size), "chi": int(chi_c.size)},
        "finite": finite,
    }
    for name in ("beta_ny", "beta_chi", "beta_pool", "delta"):
        low, high = bands[name]
        packed[name] = {"point": points[name], "low": low, "high": high}
    packed["word"] = heterogeneity_word(bands["delta"][0], bands["delta"][1]) if finite else None
    return packed
