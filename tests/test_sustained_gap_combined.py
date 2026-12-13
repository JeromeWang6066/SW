"""Combined mild and shock shifts. No city arrays."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feedback.sustained_gap import correct_day, correct_day_combined, select_shock_kappa  # noqa: E402


def test_a_large_six_hour_gap_uses_the_larger_step() -> None:
    hist = np.full((24, 1), 10.0)
    truth = np.full((24, 1), 10.0)
    truth[:6, 0] = 40.0
    out, shock_n, _, _, _ = correct_day_combined(hist, truth, np.array([True]), 1.0)
    assert shock_n >= 1
    assert out[6, 0] == 40.0


def test_a_moderate_gap_keeps_the_four_hour_half_step() -> None:
    hist = np.full((24, 1), 10.0)
    truth = np.full((24, 1), 10.0)
    truth[:4, 0] = 14.0
    out, shock_n, _, _, _ = correct_day_combined(hist, truth, np.array([True]), 1.0)
    assert shock_n == 0
    assert out[4, 0] == 12.0
    mild, _, _, _ = correct_day(hist, truth, np.array([True]), 4, 2.0, 0.5)
    assert np.array_equal(out, mild)


def test_editing_this_hour_does_not_change_its_output() -> None:
    hist = np.full((24, 1), 10.0)
    truth = np.full((24, 1), 16.0)
    before, _, _, _, _ = correct_day_combined(hist, truth, np.array([True]), 1.0)
    truth[8, 0] = 50.0
    after, _, _, _, _ = correct_day_combined(hist, truth, np.array([True]), 1.0)
    assert after[8, 0] == before[8, 0]
    assert after[9, 0] != before[9, 0]


def test_kappa_selection_rejects_a_city_that_rises_and_prefers_the_smaller_tie() -> None:
    chosen = select_shock_kappa(
        [
            {"kappa": 1.0, "ny": 1.0, "chi": 1.0},
            {"kappa": 0.75, "ny": 1.0, "chi": 1.0},
        ],
        1.0,
        1.0,
    )
    assert chosen is not None and chosen["kappa"] == 0.75
    assert select_shock_kappa([{"kappa": 1.25, "ny": 1.1, "chi": 0.9}], 1.0, 1.0) is None
