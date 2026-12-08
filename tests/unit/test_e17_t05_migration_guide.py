"""E17-T05 AC3: the migration guide covers every schema 1 -> 2 rule and the bundle compatibility path."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from regimekit import FinanceConfig
from regimekit.config import migrate_1_to_2

pytestmark = pytest.mark.finance

ROOT = Path(__file__).resolve().parents[2]
GUIDE = (ROOT / "docs" / "migration-0.2-to-0.5.md").read_text(encoding="utf-8")
APPENDIX_A = ROOT / "tests" / "fixtures" / "configs" / "appendix_a.yaml"


def _paths(node: object, prefix: str = "") -> set[str]:
    """Dotted key paths of a nested dict (list items are skipped by index, their keys collapse to `[]`)."""
    out: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            out.add(path)
            out |= _paths(value, path)
    elif isinstance(node, list):
        for item in node:
            out |= _paths(item, f"{prefix}[]")
    return out


def _top_level(paths: set[str]) -> set[str]:
    """Drop paths below another path of the set (a moved section is one rule, not one per option)."""
    return {
        p for p in paths if not any(p.startswith(q + ".") or p.startswith(q + "[]") for q in paths if q != p)
    }


def test_e17_t05_guide_names_every_key_the_migration_removes_or_renames() -> None:
    """Every key of Appendix A schema 1 that the migration removes, and every key it adds, is in the guide."""
    v1 = YAML(typ="safe").load(APPENDIX_A)
    v1["evaluation"]["backtest"]["rolling_years"] = 4  # optional keys the migration also handles
    v2 = migrate_1_to_2(copy.deepcopy(v1))
    removed = _top_level(_paths(v1) - _paths(v2))
    added = _top_level(_paths(v2) - _paths(v1))
    assert removed, "the fixture exercises the migration"
    for path in sorted(removed):
        key = path.rsplit(".", 1)[-1]
        assert f"`{key}`" in GUIDE or f"{key}:" in GUIDE or f"`{path}`" in GUIDE, (
            f"guide does not mention {path}"
        )
    for path in sorted(added):
        key = path.rsplit(".", 1)[-1]
        assert key in GUIDE, f"guide does not mention the new key {path}"


@pytest.mark.parametrize(
    "rule",
    [
        "profile: core",
        "rollvol_kmeans",
        "init_strategy",
        "student_t",
        "scale_by_dt",
        "bars_per_day",
        "missing_returns",
    ],
)
def test_e17_t05_guide_covers_the_special_cases(rule: str) -> None:
    """The rules that are not plain renames are spelled out."""
    assert rule in GUIDE


def test_e17_t05_guide_covers_the_bundle_compatibility_path() -> None:
    """Bundle version 1 -> 2: what loads, what is read how, what saving writes."""
    for needle in (
        "bundle_version: 1",
        "snapshots.json",
        "extensions/regimekit.json",
        "bundle version 2",
        "provenance.json",
    ):
        assert needle in GUIDE, needle


def test_e17_t05_migrated_appendix_a_validates_as_finance_config() -> None:
    """The migrated schema 1 configuration is a valid `FinanceConfig` (`validate-config` checks this)."""
    v1 = YAML(typ="safe").load(APPENDIX_A)
    cfg = FinanceConfig.model_validate(migrate_1_to_2(copy.deepcopy(v1)))
    assert cfg.schema_version == 2
