"""E17-T05: the finance tutorial (`docs/tutorials/dax_regimes.py`) runs offline in under ten minutes.

`main` asserts the key outputs itself (turbulent-regime occupancy within the documented range, ordered
volatilities, finite forecast, a grid with one row per cell, an alert on the turbulent regime, a strategy
trace of 0/1 positions, fitted correlations of the two-index model near the truth); this test runs it and
checks the returned numbers.
Run by the nox `examples` session (`-m slow`, nightly).
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.finance]

ROOT = Path(__file__).resolve().parents[2]
TUTORIAL = ROOT / "docs" / "tutorials" / "dax_regimes.py"
BUDGET_SECONDS = 600.0  # AC1


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("dax_regimes_tutorial", TUTORIAL)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_e17_t05_tutorial_runs_offline_within_ten_minutes_and_asserts_its_outputs(tmp_path: Path) -> None:
    """AC1: every step runs from the presets and fixtures, with its asserted key outputs."""
    tutorial = _load()
    started = time.perf_counter()
    result = tutorial.main(tmp_path)
    elapsed = time.perf_counter() - started
    assert elapsed < BUDGET_SECONDS, f"tutorial took {elapsed:.0f} s"
    lo, hi = tutorial.TURBULENT_OCCUPANCY
    assert lo <= result["turbulent_occupancy"] <= hi
    assert result["fan_chart"].is_file()
    assert result["grid_rows"] == 2
    assert result["alerts"] >= 1
    assert result["backtest"]["folds"] >= 2
    assert len(result["two_index_rho"]) == 2
    assert result["two_index_rho"][0] < result["two_index_rho"][1], "the turbulent regime is more correlated"
