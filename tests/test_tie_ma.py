"""Tie rule and moving-average persistence. No city arrays."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feedback.add_below_gate import gap_wins, holdout_audit, holdout_wins  # noqa: E402
from src.feedback.sustained_gap import correct_day  # noqa: E402
from src.feedback.tie_ma import (  # noqa: E402
    consecutive_summary,
    fired_pairs,
    persistence_adopted,
    through_origin_slope,
)


def _solve_old():
    spec = importlib.util.spec_from_file_location("cell_affine_v2_tie", ROOT / "scripts" / "19_cell_affine_v2.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.solve_old


def test_gap_rule_counts_equality_and_rejects_the_millionth() -> None:
    gap = np.array([0.0, 1e-6, 1e-6 + 1e-9, -0.1])
    assert np.array_equal(gap_wins(gap, ties_win=True), np.array([True, True, True, False]))
    assert np.array_equal(gap_wins(gap, ties_win=False), np.array([False, False, True, False]))


def test_exact_forecast_is_a_tie_and_wins_only_under_the_new_rule() -> None:
    pred = np.ones((72, 1))
    found = holdout_audit(pred, pred.copy(), _solve_old(), np.array([True]))
    assert int(found["leq"][0]) == 3
    assert int(found["margin"][0]) == 0
    assert found["comparisons"] == 3
    assert found["exact_tie"] == 3
    assert found["tiny"] == 0
    assert found["margin_win"] == 0
    assert found["worse"] == 0
    assert int(holdout_wins(pred, pred.copy(), _solve_old(), np.array([True]), ties_win=True)[0]) == 3


def test_constant_bias_wins_under_both_rules() -> None:
    pred = np.ones((72, 1))
    truth = np.full((72, 1), 4.0)
    found = holdout_audit(pred, truth, _solve_old(), np.array([True]))
    assert int(found["leq"][0]) == 3
    assert int(found["margin"][0]) == 3
    assert found["margin_win"] == 3
    assert found["exact_tie"] + found["tiny"] + found["margin_win"] + found["worse"] == found["comparisons"]


def test_through_origin_slope_and_the_unit_interval() -> None:
    assert through_origin_slope(np.array([2.0, 2.0]), np.array([1.0, 1.0])) == 0.5
    assert math.isnan(through_origin_slope(np.zeros(0), np.zeros(0)))
    assert persistence_adopted(0.5)
    assert persistence_adopted(1.0)
    assert not persistence_adopted(0.0)
    assert not persistence_adopted(-0.2)
    assert not persistence_adopted(1.0000001)
    assert not persistence_adopted(float("nan"))


def test_fired_pairs_match_the_moving_average_gate() -> None:
    hist = np.full((24, 2), 10.0)
    truth = np.full((24, 2), 10.0)
    truth[:8, 0] = 16.0
    truth[:8, 1] = 11.0
    eligible = np.array([True, True])
    out, fired, _, _ = correct_day(hist, truth, eligible, 4, 2.0, 1.0)
    level, nxt = fired_pairs(hist, truth, eligible)
    assert level.size == fired
    assert level.size > 0
    assert level[0] == 6.0
    assert nxt[0] == 6.0
    assert out[4, 0] == 16.0
    assert out[4, 1] == 10.0
    half, half_fired, _, _ = correct_day(hist, truth, eligible, 4, 2.0, 0.5)
    assert half_fired == fired
    assert half[4, 0] == 13.0
    quiet, quiet_next = fired_pairs(hist, truth, np.array([False, False]))
    assert quiet.size == 0
    assert quiet_next.size == 0


def test_sign_agreement_ignores_zeros() -> None:
    summary = consecutive_summary(np.array([1.0, -1.0, 0.0]), np.array([1.0, 1.0, 2.0]))
    assert summary["sign_agree"] == 0.5
    assert summary["both_nonzero"] == 2.0
    assert summary["slope"] == 0.0
