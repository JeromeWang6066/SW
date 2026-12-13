"""Let cells below the 150 gate join the daily correction after a holdout vote.

The published rule is docs/ADD_BELOW_GATE_PLAN.md: a vote counts only when the
absolute error falls by more than ``HOLDOUT_MARGIN``. ``holdout_audit`` also
counts the tie rule in docs/TIE_MA_PLAN.md, where equality counts as a win.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.feedback.published_hour import DAY_HOURS, fit_window

HOLDOUT_MARGIN = 1e-6
VOTE_COUNTS = (1, 2, 3)
PRIMARY_VOTES = 2


def gap_wins(gap: np.ndarray, *, ties_win: bool) -> np.ndarray:
    """True where a holdout day counts as a win.

    ``gap`` is baseline absolute error minus corrected absolute error.
    The published rule requires the drop to exceed ``HOLDOUT_MARGIN``.
    The tie rule counts a drop of zero.
    """
    values = np.asarray(gap, dtype=np.float64)
    if ties_win:
        return values >= 0.0
    return values > HOLDOUT_MARGIN


def holdout_audit(
    prediction: np.ndarray,
    target: np.ndarray,
    solve_old,
    candidates: np.ndarray,
) -> dict[str, Any]:
    """Win counts under both rules, plus how the gaps fall into four bins.

    ``leq`` counts days with corrected error at or below the fine-tune.
    ``margin`` counts days that clear ``HOLDOUT_MARGIN``. Cells outside
    ``candidates`` stay at 0 and are not fit. The four bins partition every
    candidate comparison: exact tie, a positive gap no larger than the
    margin, a margin win, and a worse correction.
    """
    pred = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(target, dtype=np.float64)
    keep = np.asarray(candidates, dtype=bool)
    if pred.shape != truth.shape or pred.ndim != 2 or pred.shape[0] % DAY_HOURS:
        raise ValueError("holdout wins expect whole days")
    if keep.shape != (pred.shape[1],):
        raise ValueError("one candidate flag per cell")
    n_days = pred.shape[0] // DAY_HOURS
    if n_days < 2:
        raise ValueError("holdout wins need two days")
    leq = np.zeros(pred.shape[1], dtype=np.int64)
    margin = np.zeros(pred.shape[1], dtype=np.int64)
    comparisons = 0
    exact_tie = 0
    tiny = 0
    margin_win = 0
    worse = 0
    if np.any(keep):
        for hold in range(n_days):
            fit_idx = np.concatenate(
                [np.arange(day * DAY_HOURS, (day + 1) * DAY_HOURS) for day in range(n_days) if day != hold]
            )
            scale, shift, offsets = fit_window(pred[fit_idx], truth[fit_idx], keep, solve_old, with_hour=True)
            start = hold * DAY_HOURS
            base = pred[start : start + DAY_HOURS]
            corrected = base * scale.reshape(1, -1) + shift.reshape(1, -1) + offsets
            held = truth[start : start + DAY_HOURS]
            base_ae = np.abs(base - held).sum(axis=0)
            corr_ae = np.abs(corrected - held).sum(axis=0)
            gap = base_ae[keep] - corr_ae[keep]
            if not np.isfinite(gap).all():
                raise RuntimeError("non-finite holdout gap")
            leq[keep] += gap_wins(gap, ties_win=True).astype(np.int64)
            margin[keep] += gap_wins(gap, ties_win=False).astype(np.int64)
            held_exact = int(np.count_nonzero(gap == 0.0))
            held_tiny = int(np.count_nonzero((gap > 0.0) & (gap <= HOLDOUT_MARGIN)))
            held_margin = int(np.count_nonzero(gap > HOLDOUT_MARGIN))
            held_worse = int(np.count_nonzero(gap < 0.0))
            if held_exact + held_tiny + held_margin + held_worse != int(gap.size):
                raise RuntimeError("holdout gap was not classified")
            comparisons += int(gap.size)
            exact_tie += held_exact
            tiny += held_tiny
            margin_win += held_margin
            worse += held_worse
    return {
        "leq": leq,
        "margin": margin,
        "comparisons": comparisons,
        "exact_tie": exact_tie,
        "tiny": tiny,
        "margin_win": margin_win,
        "worse": worse,
    }


def holdout_wins(
    prediction: np.ndarray,
    target: np.ndarray,
    solve_old,
    candidates: np.ndarray,
    *,
    ties_win: bool = False,
) -> np.ndarray:
    """How many left-out days the correction beats the fine-tune, per cell.

    Cells outside ``candidates`` stay at 0 and are not fit. The default is the
    published margin. ``ties_win`` counts a holdout whose errors are equal.
    """
    found = holdout_audit(prediction, target, solve_old, candidates)
    return found["leq"] if ties_win else found["margin"]


def admit(wins: np.ndarray, votes: int, eligible: np.ndarray) -> np.ndarray:
    """Volume-gated cells stay in. Other cells need ``votes`` winning holdouts."""
    if votes < 1:
        raise ValueError("votes must be positive")
    keep = np.asarray(eligible, dtype=bool).copy()
    keep |= np.asarray(wins) >= int(votes)
    return keep
