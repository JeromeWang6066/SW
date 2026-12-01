"""Sustained same-sign gap. No city arrays."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feedback.sustained_gap import correct_day, select_citywide, select_shock  # noqa: E402


def _flat(value: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    return np.full((24, 1), value), np.full((24, 1), value)


def test_early_hours_and_ineligible_cells_stay_put() -> None:
    hist, truth = _flat()
    truth[:6, 0] = 20.0
    out, fired, _, _ = correct_day(hist, truth, np.array([True]), 3, 0.0, 1.0)
    assert np.array_equal(out[:3], hist[:3])
    assert fired > 0
    held, held_fired, _, _ = correct_day(hist, truth, np.array([False]), 3, 0.0, 1.0)
    assert held_fired == 0
    assert np.array_equal(held, hist)


def test_same_sign_gap_shifts_by_kappa_times_the_mean() -> None:
    hist, truth = _flat(10.0)
    truth[0, 0] = 12.0
    truth[1, 0] = 14.0
    truth[2, 0] = 16.0
    out, fired, _, _ = correct_day(hist, truth, np.array([True]), 3, 1.0, 0.5)
    assert out[3, 0] == 12.0
    assert fired >= 1


def test_mixed_signs_and_zeros_do_not_fire() -> None:
    hist, truth = _flat(10.0)
    truth[0, 0] = 12.0
    truth[1, 0] = 8.0
    truth[2, 0] = 16.0
    mixed, fired, _, _ = correct_day(hist, truth, np.array([True]), 3, 0.0, 1.0)
    assert fired == 0
    assert np.array_equal(mixed, hist)
    truth[1, 0] = 10.0
    zeros, zero_fired, _, _ = correct_day(hist, truth, np.array([True]), 3, 0.0, 1.0)
    assert zero_fired == 0


def test_threshold_blocks_a_small_mean() -> None:
    hist, truth = _flat(10.0)
    truth[:3, 0] = 11.0
    blocked, fired, _, _ = correct_day(hist, truth, np.array([True]), 3, 2.0, 1.0)
    assert fired == 0
    assert np.array_equal(blocked, hist)


def test_editing_this_hour_does_not_change_its_output() -> None:
    hist, truth = _flat(10.0)
    truth[:, 0] = 14.0
    before, _, _, _ = correct_day(hist, truth, np.array([True]), 3, 0.0, 0.5)
    truth[5, 0] = 40.0
    after, _, _, _ = correct_day(hist, truth, np.array([True]), 3, 0.0, 0.5)
    assert after[5, 0] == before[5, 0]
    assert after[6, 0] != before[6, 0]


def test_selection_prefers_the_rarer_tie_and_can_reject_the_grid() -> None:
    chosen = select_citywide(
        [
            {"horizon": 3, "tau": 1.0, "kappa": 1.0, "ny": 1.0, "chi": 1.0},
            {"horizon": 6, "tau": 10.0, "kappa": 0.25, "ny": 1.0, "chi": 1.0},
        ],
        1.0,
        1.0,
    )
    assert chosen is not None
    assert chosen["tau"] == 10.0 and chosen["horizon"] == 6
    assert select_citywide([{"horizon": 3, "tau": 0.0, "kappa": 0.5, "ny": 1.1, "chi": 0.9}], 1.0, 1.0) is None


def test_shock_selection_wants_a_larger_drop_and_enough_fires() -> None:
    rows = [
        {
            "horizon": 3,
            "tau": 1.0,
            "kappa": 0.5,
            "ny": 1.0,
            "chi": 1.0,
            "fired_ny": 500,
            "fired_chi": 500,
            "fired_base_ny": 10.0,
            "fired_new_ny": 9.0,
            "fired_base_chi": 10.0,
            "fired_new_chi": 9.5,
        },
        {
            "horizon": 6,
            "tau": 10.0,
            "kappa": 0.5,
            "ny": 1.0,
            "chi": 1.0,
            "fired_ny": 200,
            "fired_chi": 200,
            "fired_base_ny": 20.0,
            "fired_new_ny": 14.0,
            "fired_base_chi": 20.0,
            "fired_new_chi": 16.0,
        },
        {
            "horizon": 6,
            "tau": 20.0,
            "kappa": 0.5,
            "ny": 1.0,
            "chi": 1.0,
            "fired_ny": 50,
            "fired_chi": 400,
            "fired_base_ny": 30.0,
            "fired_new_ny": 10.0,
            "fired_base_chi": 30.0,
            "fired_new_chi": 10.0,
        },
    ]
    chosen = select_shock(rows, 1.0, 1.0)
    assert chosen is not None and chosen["tau"] == 10.0
    assert select_shock([rows[2]], 1.0, 1.0) is None
