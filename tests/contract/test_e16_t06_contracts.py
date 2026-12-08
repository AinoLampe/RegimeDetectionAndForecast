"""E16-T06 AC3: every entry-point component of `regimekit` is covered by a `hsmmkit.testing` contract case.

The cases themselves live in `test_e10_t09_contracts.py` (gbm, clock, metrics) and `test_e11_t07_contracts.py`
(ou, merton: built there and run through `check_family`); the source is covered in
`tests/finance/test_e10_t04b_provider_source.py`. This module checks that no finance family, clock or metric
declared as an entry point is missing from them.
"""

from __future__ import annotations

from importlib import metadata

import pytest
from hsmmkit.testing import clock_contract, family_contract, metric_contract

# importing the modules registers their cases
from tests.contract import test_e10_t09_contracts as _e10  # noqa: F401
from tests.contract.test_e11_t07_contracts import MERTON_CASE, OU_CASE

pytestmark = pytest.mark.finance


def _declared(kind: str) -> set[str]:
    return {
        ep.name
        for ep in metadata.entry_points(group=f"hsmmkit.{kind}")
        if ep.dist is not None and ep.dist.name == "regimekit"
    }


def test_e16_t06_every_emission_family_has_a_family_contract_case() -> None:
    """gbm, ou and merton are all in the `family_contract` cases."""
    covered = set(family_contract.CASES) | {OU_CASE.name, MERTON_CASE.name}  # ou, merton: local cases
    assert _declared("emission") <= covered


def test_e16_t06_every_metric_has_a_metric_contract_case() -> None:
    """sharpe, max_drawdown, turnover and hit_rate are in the `metric_contract` cases."""
    assert _declared("metric") <= set(metric_contract.CASES)


def test_e16_t06_the_trading_clock_passes_the_clock_contract() -> None:
    """`trading` (resolved through the entry point) passes `check_clock`."""
    assert _declared("clock") == {"trading"}
    clock_contract.check_clock("trading")
