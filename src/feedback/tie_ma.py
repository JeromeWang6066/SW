"""Moving average of a sustained residual, and the slope of what remains.

The window and threshold are the citywide rule already frozen by the
sustained-gap validation. The scale is either 1 or the through-origin slope
on validation. It is not chosen from a grid. See docs/TIE_MA_PLAN.md.
"""

from __future__ import annotations

import numpy as np

from src.feedback.published_hour import DAY_HOURS

HORIZON = 4
TAU = 2.0
MIN_FIRED = 200


def through_origin_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Slope of ``y`` on ``x`` through the origin. Empty or zero ``x`` is nan."""
    left = np.asarray(x, dtype=np.float64).ravel()
    right = np.asarray(y, dtype=np.float64).ravel()
    if left.shape != right.shape:
        raise ValueError("x and y must have the same length")
    energy = float(np.dot(left, left))
    if not np.isfinite(energy) or energy == 0.0:
        return float("nan")
    slope = float(np.dot(left, right) / energy)
    if not np.isfinite(slope):
        return float("nan")
    return slope


def persistence_adopted(slope: float) -> bool:
    """True when the measured fraction can be used as a scale on the average."""
    return bool(np.isfinite(slope) and 0.0 < float(slope) <= 1.0)


def fired_pairs(
    historical: np.ndarray,
    truth: np.ndarray,
    eligible: np.ndarray,
    horizon: int = HORIZON,
    tau: float = TAU,
) -> tuple[np.ndarray, np.ndarray]:
    """Moving-average level and the next residual on hours the gate opens.

    One day, shape ``(24, cells)``. The gate matches ``correct_day``: the
    window stays inside the day, every residual shares a strict sign, and the
    absolute average exceeds ``tau``.
    """
    hist = np.asarray(historical, dtype=np.float64)
    observed = np.asarray(truth, dtype=np.float64)
    keep = np.asarray(eligible, dtype=bool)
    if hist.shape != observed.shape or hist.ndim != 2 or hist.shape[0] != DAY_HOURS:
        raise ValueError("a day must be 24 hours by cells")
    if keep.shape != (hist.shape[1],):
        raise ValueError("one eligible flag per cell")
    levels: list[np.ndarray] = []
    nxt: list[np.ndarray] = []
    width = int(horizon)
    for hour in range(width, DAY_HOURS):
        window = observed[hour - width : hour] - hist[hour - width : hour]
        signs = np.sign(window)
        consistent = np.all(signs == signs[:1], axis=0) & np.all(signs != 0.0, axis=0)
        center = window.mean(axis=0)
        gate = keep & consistent & (np.abs(center) > float(tau))
        if np.any(gate):
            levels.append(center[gate])
            nxt.append(observed[hour, gate] - hist[hour, gate])
    if not levels:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty
    return np.concatenate(levels), np.concatenate(nxt)


def consecutive_pairs(
    historical: np.ndarray,
    truth: np.ndarray,
    eligible: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Residuals at hour ``t`` and ``t+1`` on eligible cells. One day."""
    hist = np.asarray(historical, dtype=np.float64)
    observed = np.asarray(truth, dtype=np.float64)
    keep = np.asarray(eligible, dtype=bool)
    if hist.shape != observed.shape or hist.ndim != 2 or hist.shape[0] != DAY_HOURS:
        raise ValueError("a day must be 24 hours by cells")
    if keep.shape != (hist.shape[1],):
        raise ValueError("one eligible flag per cell")
    residual = observed[:, keep] - hist[:, keep]
    return residual[:-1].ravel().copy(), residual[1:].ravel().copy()


def pair_summary(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Through-origin slope, correlation, and mean absolute size of a pair sample."""
    left = np.asarray(x, dtype=np.float64).ravel()
    right = np.asarray(y, dtype=np.float64).ravel()
    if left.shape != right.shape:
        raise ValueError("x and y must have the same length")
    correlation = float("nan")
    if left.size > 1 and float(np.std(left)) > 0.0 and float(np.std(right)) > 0.0:
        correlation = float(np.corrcoef(left, right)[0, 1])
    mean_ratio = float("nan")
    if left.size and np.all(left != 0.0):
        mean_ratio = float(np.mean(right / left))
    return {
        "n": float(left.size),
        "slope": through_origin_slope(left, right),
        "correlation": correlation,
        "mean_abs_x": float(np.mean(np.abs(left))) if left.size else float("nan"),
        "mean_abs_y": float(np.mean(np.abs(right))) if right.size else float("nan"),
        "mean_ratio": mean_ratio,
    }


def consecutive_summary(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    """Lag-1 summary. Sign agreement ignores pairs where either residual is zero."""
    x = np.asarray(left, dtype=np.float64).ravel()
    y = np.asarray(right, dtype=np.float64).ravel()
    summary = pair_summary(x, y)
    both = (x != 0.0) & (y != 0.0)
    summary["both_nonzero"] = float(np.count_nonzero(both))
    if np.any(both):
        summary["sign_agree"] = float(np.mean(np.sign(x[both]) == np.sign(y[both])))
    else:
        summary["sign_agree"] = float("nan")
    return summary
