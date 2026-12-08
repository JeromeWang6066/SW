"""Per-seed city slopes. No city arrays."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feedback.beta_heterogeneity import fresh_city_beta  # noqa: E402


def _script():
    spec = importlib.util.spec_from_file_location("beta_per_seed_script", ROOT / "scripts" / "34_beta_per_seed.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_short_or_out_of_range_slope_is_not_used() -> None:
    assert fresh_city_beta(0.5, 200)["adopted"] is True
    assert fresh_city_beta(0.5, 199)["adopted"] is False
    assert fresh_city_beta(0.0, 5000)["adopted"] is False
    assert fresh_city_beta(1.2, 5000)["adopted"] is False
    assert fresh_city_beta(float("nan"), 5000)["adopted"] is False
    assert fresh_city_beta(0.4, 3963)["n"] == 3963


def test_seed_42_is_not_scored_again() -> None:
    script = _script()
    assert script.NEW_SEEDS == (43, 44, 45, 46, 47, 48)
    assert 42 not in script.NEW_SEEDS
    assert "test" not in script.VAL_SPLITS
    assert script.COPIED_SEED == 42
