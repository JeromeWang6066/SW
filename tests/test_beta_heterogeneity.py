"""City slopes and the one-sided cap. No city arrays."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feedback.beta_heterogeneity import (  # noqa: E402
    block_slope_interval,
    city_scales,
    heterogeneity_word,
    shrinkage_beta,
    shrinkage_weight,
    smaller_beta,
    smaller_scales,
    slope_from_sums,
)

NY = 0.5569426622672518
CHI = 0.4026362582477974
POOL = 0.5047460097946708


def _script():
    spec = importlib.util.spec_from_file_location("beta_heterogeneity_script", ROOT / "scripts" / "33_beta_heterogeneity.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_shrinkage_uses_the_fixed_hour_weight() -> None:
    assert shrinkage_weight(6265, 2000) == 6265 / 8265
    assert abs(shrinkage_beta(NY, POOL, 6265, 2000) - 0.5443) < 5e-5
    assert abs(shrinkage_beta(CHI, POOL, 3963, 2000) - 0.4369) < 5e-5
    assert abs(shrinkage_beta(CHI, POOL, 3963, 1000) - 0.4232) < 5e-5
    assert abs(shrinkage_beta(NY, POOL, 6265, 4000) - 0.5366) < 5e-5
    assert np.isnan(shrinkage_weight(0, 0))
    assert np.isnan(shrinkage_beta(NY, POOL, 0, 0))


def test_smaller_cap_never_exceeds_the_pool_and_does_not_invent_a_fallback() -> None:
    assert smaller_beta(NY, POOL) == POOL
    assert smaller_beta(CHI, POOL) == CHI
    assert city_scales(NY, CHI) == {"ny": NY, "chi": CHI}
    assert smaller_scales(NY, CHI, POOL) == {"ny": POOL, "chi": CHI}
    assert city_scales(NY, -0.2) is None
    assert smaller_scales(NY, -0.2, POOL) is None
    assert smaller_scales(NY, 0.0, POOL) is None


def test_day_sums_match_a_repeated_pair() -> None:
    assert slope_from_sums(2.0, 4.0) == 0.5
    assert np.isnan(slope_from_sums(1.0, 0.0))


def test_separate_city_resamples_keep_a_known_gap() -> None:
    ny_cross = np.full(6, 2.0)
    ny_energy = np.full(6, 4.0)
    chi_cross = np.full(6, 1.0)
    chi_energy = np.full(6, 4.0)
    found = block_slope_interval(ny_cross, ny_energy, chi_cross, chi_energy, n_rep=40, seed=0)
    again = block_slope_interval(ny_cross, ny_energy, chi_cross, chi_energy, n_rep=40, seed=0)
    assert found["finite"] is True
    assert found["word"] == "两城保持比例不同"
    assert found["beta_ny"]["low"] == found["beta_ny"]["high"] == 0.5
    assert found["beta_chi"]["point"] == 0.25
    assert found["delta"]["point"] == 0.25
    assert found["delta"]["low"] > 0.0
    assert found["beta_pool"]["point"] == 0.375
    assert again["delta"]["low"] == found["delta"]["low"]
    assert again["delta"]["high"] == found["delta"]["high"]


def test_identical_cities_are_not_called_different() -> None:
    cross = np.full(5, 2.0)
    energy = np.full(5, 4.0)
    found = block_slope_interval(cross, energy, cross, energy, n_rep=30, seed=0)
    assert found["finite"] is True
    assert found["delta"]["point"] == 0.0
    assert found["word"] == "无法区分"
    assert heterogeneity_word(0.0, 0.1) == "无法区分"
    assert heterogeneity_word(-0.1, 0.0) == "无法区分"
    assert heterogeneity_word(0.0, 0.0) == "无法区分"
    assert heterogeneity_word(0.1, 0.2) == "两城保持比例不同"


def test_a_silent_day_stays_in_the_frame_and_zero_energy_stops() -> None:
    cross = np.array([2.0, 0.0, 2.0])
    energy = np.array([4.0, 0.0, 4.0])
    found = block_slope_interval(cross, energy, cross, energy, n_rep=25, seed=1)
    assert found["days"]["ny"] == 3
    assert found["beta_ny"]["point"] == 0.5
    assert found["beta_chi"]["point"] == 0.5
    empty = np.zeros(4)
    stopped = block_slope_interval(empty, empty, empty, empty, n_rep=10, seed=0)
    assert stopped["finite"] is False
    assert stopped["word"] is None
    assert np.isnan(stopped["delta"]["low"])


def test_scored_arms_leave_out_shrinkage_and_the_gate() -> None:
    script = _script()
    names = [item[0] for item in script.SENTENCES]
    assert names == [
        "persist_vs_new",
        "city_vs_new",
        "smaller_vs_new",
        "city_vs_persist",
        "smaller_vs_persist",
    ]
    assert "test" not in script.VAL_SPLITS
    assert script.SHRINK_MS == (1000, 2000, 4000)
