"""E16-T06: `regimekit` is an entry-point plug-in of `hsmmkit` (discovery, presets, no import-time work)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest
from hsmmkit.plugins import REGISTRY

pytestmark = pytest.mark.finance

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "regimekit"
HSMMKIT = [sys.executable, "-c", "from hsmmkit.cli.app import main; main()"]
HIDE_REGIMEKIT = (
    "import importlib.metadata as m\n"
    "_orig = m.entry_points\n"
    "m.entry_points = lambda **kw: [e for e in _orig(**kw) if e.dist is None or e.dist.name != 'regimekit']\n"
    "from hsmmkit.cli.app import main\n"
    "main()\n"
)
EXPECTED = {
    ("clock", "trading"),
    ("transform", "log_returns"),
    ("source", "provider"),
    ("emission", "gbm"),
    ("emission", "ou"),
    ("emission", "merton"),
    ("init", "rollvol_kmeans"),
    ("metric", "sharpe"),
    ("metric", "max_drawdown"),
    ("metric", "turnover"),
    ("metric", "hit_rate"),
    ("preset", "finance/dax_3state_gbm_nb"),
    ("preset", "finance/two_regime_sanity"),
}


def _run(args: list[str], cwd: Path | None = None, *, hide: bool = False) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-c", HIDE_REGIMEKIT, *args] if hide else [*HSMMKIT, *args]
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)


def test_e16_t06_entry_points_declare_every_finance_component() -> None:
    """The installed `regimekit` distribution declares exactly the components of the ticket."""
    found = {
        (ep.group.removeprefix("hsmmkit."), ep.name)
        for ep in metadata.entry_points()
        if ep.group.startswith("hsmmkit.") and ep.dist is not None and ep.dist.name == "regimekit"
    }
    assert found == EXPECTED


def test_e16_t06_plugins_list_shows_every_component_with_distribution_regimekit() -> None:
    """AC1: `hsmmkit plugins list` lists each component as loaded, distribution `regimekit`."""
    res = _run(["plugins", "list"])
    assert res.returncode == 0, res.stderr
    rows = {tuple(line.split()[:2]): line.split() for line in res.stdout.splitlines() if "regimekit" in line}
    assert set(rows) == EXPECTED
    assert all(r[2] == "regimekit" and r[-1] == "loaded" for r in rows.values()), rows


def test_e16_t06_presets_list_shows_the_finance_presets() -> None:
    """AC1: `hsmmkit presets list` shows `finance/*`."""
    res = _run(["presets", "list"])
    assert res.returncode == 0, res.stderr
    assert "finance/dax_3state_gbm_nb" in res.stdout
    assert "finance/two_regime_sanity" in res.stdout


def test_e16_t06_import_regimekit_registers_nothing() -> None:
    """AC2: after `import regimekit` every entry point is still unloaded; the source has no registration."""
    code = (
        "import json, regimekit\n"
        "from hsmmkit.plugins import REGISTRY\n"
        "print(json.dumps([[i.kind, i.name, i.status] for i in REGISTRY.plugin_infos()"
        " if i.distribution == 'regimekit']))\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    infos = json.loads(res.stdout.strip().splitlines()[-1])
    assert {(k, n) for k, n, _ in infos} == EXPECTED
    assert [i for i in infos if i[2] == "loaded"] == []
    pattern = re.compile(
        r"REGISTRY\.register\(|@register\(|register_preset\(|metrics\.registry import metric\b"
    )
    offenders = [p.name for p in SRC.rglob("*.py") if pattern.search(p.read_text(encoding="utf-8"))]
    assert offenders == []
    assert not (SRC / "_register.py").exists()


@pytest.mark.parametrize("preset", ["finance/dax_3state_gbm_nb", "finance/two_regime_sanity"])
def test_e16_t06_core_validate_config_accepts_the_preset_with_regimekit_installed(
    tmp_path: Path, preset: str
) -> None:
    """AC4: write the preset and its synthetic data, then `hsmmkit validate-config` succeeds."""
    assert _run(["presets", "write", preset, str(tmp_path)]).returncode == 0
    res = _run(["validate-config", f"{preset.rpartition('/')[2]}.yaml"], cwd=tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "emission family: gbm" in res.stdout


def test_e16_t06_validate_config_fails_with_the_registered_names_without_regimekit(tmp_path: Path) -> None:
    """AC4: with the `regimekit` entry points hidden, the same preset names the registered clocks."""
    assert _run(["presets", "write", "finance/two_regime_sanity", str(tmp_path)]).returncode == 0
    res = _run(["validate-config", "two_regime_sanity.yaml"], cwd=tmp_path, hide=True)
    assert res.returncode != 0
    out = res.stdout + res.stderr
    assert "unknown clock 'trading'" in out
    assert "registered: calendar, steps" in out  # the registered names are listed


def test_e16_t06_every_entry_point_loads_and_resolves_through_the_registry() -> None:
    """Each declared component can be fetched by name (imports its module)."""
    for kind, name in sorted(EXPECTED):
        assert REGISTRY.get(kind, name) is not None, (kind, name)  # type: ignore[arg-type]
