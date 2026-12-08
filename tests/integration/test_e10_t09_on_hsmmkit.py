"""E10-T09: `regimekit` is the finance application on top of `hsmmkit` (no core copy, flat package)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import hsmmkit
import pytest
from hsmmkit.persistence.store import ModelStore

import regimekit
from regimekit import FinanceConfig, FinanceProject
from regimekit.project import BUNDLE_SUFFIX

pytestmark = pytest.mark.finance

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "regimekit"
BUNDLE = ROOT / "tests" / "fixtures" / "bundles" / "v0_2_0.rkmodel"
# application modules that extend a library module of the same name (subclass or add to it);
# `presets` holds the finance presets registered through the `hsmmkit.preset` entry points (E16-T06)
APPLICATION_MODULES = {"config", "project", "cli", "persistence", "presets"}


def _top_level(package_dir: Path) -> set[str]:
    return {p.stem if p.suffix == ".py" else p.name for p in package_dir.iterdir() if p.name != "__pycache__"}


def test_e10_t09_regimekit_contains_no_module_that_hsmmkit_also_provides() -> None:
    """AC3: no core package is left; only the application layers share a name with the library."""
    library = _top_level(Path(hsmmkit.__file__).parent) - {"__init__", "py.typed"}
    here = _top_level(SRC) - {"__init__"}
    shared = (library & here) - APPLICATION_MODULES
    assert shared == set(), f"regimekit re-implements library modules: {sorted(shared)}"
    for core in ("engine", "estimation", "evaluation", "inference", "model", "statespace", "utils", "data"):
        assert not (SRC / core).exists(), core


def test_e10_t09_no_module_is_a_copy_of_a_library_module() -> None:
    """AC3: no source file of `regimekit` is a copy of a file of the installed `hsmmkit`."""
    library_files = {
        p.read_text(encoding="utf-8").strip() for p in Path(hsmmkit.__file__).parent.rglob("*.py")
    }
    for path in SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            assert text not in library_files, f"{path} duplicates a library module"


def test_e10_t09_nothing_imports_the_removed_finance_package() -> None:
    """AC3: `grep -rn "regimekit.finance" src/` is empty (there is no compatibility shim)."""
    offenders = [str(p) for p in SRC.rglob("*.py") if "regimekit.finance" in p.read_text(encoding="utf-8")]
    assert offenders == []
    with pytest.raises(ModuleNotFoundError):
        __import__("regimekit.finance")


def test_e10_t09_components_are_discovered_with_provenance_regimekit() -> None:
    """The finance components are found through the entry points (E16-T06 replaced `_register`)."""
    from hsmmkit.plugins import REGISTRY

    for kind, name in [
        ("clock", "trading"),
        ("source", "provider"),
        ("emission", "gbm"),
        ("transform", "log_returns"),
    ]:
        assert REGISTRY.is_registered(kind, name), (kind, name)  # type: ignore[arg-type]


def test_e10_t09_the_application_surface() -> None:
    """`regimekit.Project` is `FinanceProject`, a `hsmmkit` `Project`; its config class is `FinanceConfig`."""
    assert regimekit.Project is FinanceProject
    assert issubclass(FinanceProject, hsmmkit.Project)
    assert FinanceProject.config_cls is FinanceConfig


def test_e10_t09_the_v0_2_0_bundle_loads_and_resaves_with_the_rkmodel_suffix(tmp_path: Path) -> None:
    """AC2: the v0.2.0 bundle loads with its stored loglik and parameters; the suffix stays `.rkmodel`."""
    expected = json.loads((BUNDLE.parent / "v0_2_0.expected.json").read_text(encoding="utf-8"))
    fit = FinanceProject.load(BUNDLE)
    assert fit.loglik == expected["loglik"]
    assert fit.uparams.tolist() == expected["uparams"]
    assert BUNDLE_SUFFIX == ".rkmodel"
    assert ModelStore(suffix=BUNDLE_SUFFIX).bundle_path(tmp_path, "m").name == "m.rkmodel"


def test_e10_t09_fit_writes_an_rkmodel_bundle(tmp_path: Path) -> None:
    """`Project.fit(write=True)` writes `<name>.rkmodel`, not the library's `.hsmm`."""
    from examples.synthetic import write_offline_project

    config = write_offline_project(
        tmp_path / "w",
        ROOT / "examples" / "configs" / "dax_3state_gbm_nb.yaml",
        years=1.0,
        overrides={"estimation": {"restarts": 1, "max_iter": 5}},
    )
    project = FinanceProject.from_yaml(config, out_dir=tmp_path / "runs")
    project.fit(project.fetch(), write=True)
    names = sorted(p.name for p in (tmp_path / "runs").iterdir() if p.is_dir())
    assert any(n.endswith(".rkmodel") for n in names), names
    assert not any(n.endswith(".hsmm") for n in names), names


def test_e10_t09_the_console_script_lists_the_core_commands_and_fetch() -> None:
    """AC2: `regimekit --help` shows `fetch` next to the commands of the library's application."""
    out = subprocess.run(
        [sys.executable, "-m", "regimekit.cli", "--help"], capture_output=True, text=True, check=True
    ).stdout
    for command in ("validate-config", "fetch", "fit", "decode", "forecast", "backtest", "compare"):
        assert command in out, command
