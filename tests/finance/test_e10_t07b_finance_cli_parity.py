"""E10-T07b: the finance app is the core app plus `fetch`; `regimekit.Project` is the finance facade."""

from __future__ import annotations

import tomllib
from pathlib import Path

import hsmmkit.cli.app as core_app_module
import pytest
from hsmmkit.cli.app import exit_code_of
from hsmmkit.project import Project

import regimekit
from regimekit.cli import app as finance_app
from regimekit.config import FinanceConfig
from regimekit.errors import ProviderError
from regimekit.project import FinanceProject

pytestmark = pytest.mark.finance

ROOT = Path(__file__).resolve().parents[2]


def test_e10_t07b_finance_app_is_the_core_commands_plus_fetch() -> None:
    """AC1/AC2: the finance app has every core command, `fetch` and `ui`; the core app has no `fetch`."""
    core = {c.name for c in core_app_module.app.registered_commands}
    finance = {c.name for c in finance_app.registered_commands}
    assert finance == core | {"fetch", "ui"}  # `ui`: ST-82
    assert "fetch" not in core
    assert finance_app.context.config_cls is FinanceConfig
    assert finance_app.context.project_cls is FinanceProject


def test_e10_t07b_provider_error_exits_5_in_the_finance_app_only() -> None:
    """The finance module registers `ProviderError -> 5`; `DataError` keeps 3."""
    assert exit_code_of(ProviderError("x")) == 5
    assert issubclass(ProviderError, Exception)


def test_e10_t07b_regimekit_project_is_the_finance_facade() -> None:
    """AC4: `from regimekit import Project` is `FinanceProject`, a subclass of the core `Project`."""
    assert regimekit.Project is FinanceProject
    assert issubclass(FinanceProject, Project)
    assert FinanceProject.config_cls is FinanceConfig
    assert Project.config_cls is not FinanceConfig
    for method in ("fetch", "fetch_inputs"):
        assert hasattr(FinanceProject, method)
        assert not hasattr(Project, method)


def test_e10_t07b_console_scripts() -> None:
    """`regimekit` points at the finance app; the core application is the `hsmmkit` script."""
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    assert scripts["regimekit"] == "regimekit.cli:main"
    assert "regimekit-core" not in scripts  # the core application is the `hsmmkit` console script


def test_e10_t07b_the_recovery_grid_uses_the_trading_clock_when_finance_is_imported() -> None:
    """`recovery_clock()` picks the year clock with the fewest days per year: `trading` with finance."""
    from hsmmkit.estimation.recovery import nominal_dt, recovery_clock

    assert recovery_clock() == "trading"
    assert nominal_dt() == 1 / 252


def test_e10_t07b_offline_loading_is_blocked_only_for_network_sources() -> None:
    """`needs_network` is False in the core, and True for the finance `provider` source."""
    from hsmmkit.config.yaml_io import load_config

    cfg = load_config(ROOT / "tests/fixtures/configs/v2/appendix_a_v2.yaml", FinanceConfig)
    assert FinanceProject(cfg).needs_network() is True
    assert Project.needs_network(FinanceProject(cfg)) is False
