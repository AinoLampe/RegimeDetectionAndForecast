"""ST-83: the form model of Training Mode."""

from __future__ import annotations

import ast
import datetime as dt
from pathlib import Path

import pytest
from hsmmkit.config.yaml_io import load_config

from regimekit.config import FinanceConfig
from regimekit.ui import form as forms
from regimekit.ui import store
from regimekit.ui.workspace import Workspace, check_name
from tests.helpers.ui_fixtures import csv_bytes, small_form

pytestmark = pytest.mark.finance

EXAMPLES = sorted((Path(__file__).parents[2] / "examples" / "configs").glob("*.yaml"))


def _required(**values: object) -> forms.Form:
    """Required."""
    form = forms.Form()
    form.values.update({"emission": "gbm", "duration": "negbin", "symbols": "^GDAXI", "start": "2015-01-01"})
    form.values.update(values)
    form.set_n_states(3)
    return form


def test_st_83_required_fields_only_give_a_valid_config(tmp_path: Path) -> None:
    """ST-83: required fields only give a valid config."""
    config = forms.build_config(_required(), cache_dir=tmp_path)
    path = tmp_path / "config.yaml"
    path.write_text(forms.to_yaml(config), encoding="utf-8")
    reloaded = load_config(path, FinanceConfig)
    assert reloaded.model.n_states == 3
    assert config.data.cache.dir == tmp_path


@pytest.mark.parametrize("emission", forms.EMISSION_FAMILIES)
@pytest.mark.parametrize("duration", forms.DURATION_FAMILIES)
def test_st_83_every_curated_family_combination_builds(emission: str, duration: str) -> None:
    """ST-83: every curated family combination builds."""
    config = forms.build_config(_required(emission=emission, duration=duration))
    expected = "explicit" if duration in forms.EXPLICIT_DURATIONS else "expanded"
    assert config.model.engine == expected


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_st_83_shipped_examples_round_trip(path: Path) -> None:
    """ST-83: shipped examples round trip."""
    original = load_config(path, FinanceConfig)
    exported = forms.build_config(forms.from_yaml(path.read_text(encoding="utf-8")))
    assert exported.model_dump(exclude={"warnings"}) == original.model_dump(exclude={"warnings"})


def test_st_83_yaml_keeps_settings_without_a_field() -> None:
    """ST-83: yaml keeps settings without a field."""
    config = forms.build_config(_required())
    config.output.write = ["posterior"]
    form = forms.from_yaml(forms.to_yaml(config))
    assert forms.build_config(form).output.write == ["posterior"]


def test_st_83_missing_required_fields_are_named() -> None:
    """ST-83: missing required fields are named."""
    with pytest.raises(forms.FormError) as caught:
        forms.build_config(forms.Form())
    assert {e.field for e in caught.value.errors} >= set(forms.REQUIRED)


@pytest.mark.parametrize(
    ("values", "field"),
    [
        ({"gbm_sigma": "0.1, abc"}, "gbm_sigma"),
        ({"gbm_sigma": "0.1"}, "gbm_sigma"),
        ({"gbm_sigma": "-0.1, 0.2, 0.3"}, "gbm_sigma"),
        ({"gbm_sigma": "nan, 0.2, 0.3"}, "gbm_sigma"),
        ({"gbm_sigma": ","}, "gbm_sigma"),
        ({"start": "01.02.2015"}, "start"),
        ({"end": "2014-01-01"}, "end"),
        ({"start": (dt.date.today() + dt.timedelta(days=10)).isoformat()}, "start"),
        ({"symbols": "A B"}, "symbols"),
        ({"symbols": "AAA, AAA"}, "symbols"),
        ({"max_iter": 0}, "max_iter"),
        ({"tol_f": "inf"}, "tol_f"),
        ({"tol_g": "x"}, "tol_g"),
        ({"quantiles": "0.5, 2"}, "quantiles"),
        ({"r": "1.5, 2, 2"}, "r"),
        ({"r": ""}, "r"),
        ({"scheme": "rolling"}, "rolling_window"),
        ({"covariates": [{"name": "", "series": ""}]}, "covariates"),
    ],
)
def test_st_83_bad_input_names_the_field(values: dict[str, object], field: str) -> None:
    """ST-83: bad input names the field."""
    form = _required()
    form.values.update(values)
    with pytest.raises(forms.FormError) as caught:
        forms.build_config(form)
    assert field in {e.field for e in caught.value.errors}, caught.value.errors


def test_st_83_covariate_rows_become_config_entries() -> None:
    """ST-83: covariate rows become config entries."""
    row = {"name": "vix", "provider": "fred", "series": "VIXCLS", "lag": 1, "missing": "ffill"}
    row |= {"max_staleness": 5, "transform": ["log"], "use": ["transition"]}
    form = _required(covariates=[dict(row)])
    config = forms.build_config(form)
    assert config.model.transition.covariates == ["vix"]
    assert config.model.duration.covariates == []
    form.values["covariates"] = [dict(row), dict(row)]
    with pytest.raises(forms.FormError, match="used twice"):
        forms.build_config(form)
    form.values["covariates"] = [dict(row, use=[])]
    with pytest.raises(forms.FormError, match="choose what it influences"):
        forms.build_config(form)


def test_st_83_other_strategies() -> None:
    """ST-83: other strategies."""
    assert forms.build_config(_required(strategy="none")).evaluation.strategy is None
    config = forms.build_config(_required(strategy="regime_target_vol"))
    assert config.evaluation.strategy is not None
    assert config.evaluation.strategy.type == "regime_target_vol"


def test_st_83_per_state_defaults_follow_the_number_of_regimes() -> None:
    """ST-83: per state defaults follow the number of regimes."""
    form = forms.Form()
    form.set_n_states(3)
    form.values["sojourn"] = "1, 2, 3"
    form.set_n_states(4)
    assert len(form.values["gbm_sigma"].split(",")) == 4
    assert form.values["sojourn"] == "1, 2, 3"


def test_st_83_bad_yaml_is_reported() -> None:
    """ST-83: bad yaml is reported."""
    for text, message in (
        ("a: [", "cannot read"),
        ("- 1", "not a configuration"),
        ("a: 1", "schema_version"),
    ):
        with pytest.raises(forms.FormError, match=message):
            forms.from_yaml(text)


def test_st_83_field_of_maps_config_paths() -> None:
    """ST-83: field of maps config paths."""
    assert forms.field_of("model.emission.params.sigma.init", {"emission": "gbm"}) == "gbm_sigma"
    assert forms.field_of("data.source.symbols[0]") == "symbols"
    assert forms.field_of("output") == ""
    assert forms.field_of(None) == ""


def test_st_83_csv_upload_is_checked(tmp_path: Path) -> None:
    """ST-83: csv upload is checked."""
    workspace = Workspace.open(tmp_path)
    prices, series = csv_bytes()
    info = store.store_csv(workspace, "IDX", prices, series=False, adjusted=False)
    assert info.rows > 700
    assert (workspace.uploads / "IDX.csv").read_bytes() == prices
    store.store_csv(workspace, "VIX", series, series=True, adjusted=False)
    for name, content in (
        ("IDX", b"a,b\n1,2\n"),
        ("IDX", b"time,close\nyesterday,1\ntoday,2\n"),
        ("IDX", b"time,close\n2020-01-01,1\n"),
        ("../IDX", prices),
        (".hidden", prices),
    ):
        with pytest.raises(ValueError):  # noqa: PT011  (several messages)
            store.store_csv(workspace, name, content, series=False, adjusted=False)
    assert (workspace.uploads / "IDX.csv").read_bytes() == prices  # a rejected file replaces nothing


def test_st_83_missing_csv_files(tmp_path: Path) -> None:
    """ST-83: missing csv files."""
    config = forms.build_config(small_form())
    assert store.csv_names(config) == ["IDX", "VIX"]
    assert store.missing_csv(config, tmp_path) == ["IDX", "VIX"]


@pytest.mark.parametrize("name", ["", " x", "a/b", "..", "CON", "nul.txt", "x" * 200, "end."])
def test_st_83_invalid_model_names(name: str) -> None:
    """ST-83: invalid model names."""
    with pytest.raises(ValueError, match="use 1-80"):
        check_name(name)


def test_st_83_form_modules_do_not_import_streamlit() -> None:
    """ST-83: form modules do not import streamlit."""
    root = Path(forms.__file__).parent
    for module in ("form", "store", "jobs", "worker", "workspace", "charts", "launch", "__init__"):
        tree = ast.parse((root / f"{module}.py").read_text(encoding="utf-8"))
        imported = [
            name
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for name in (
                [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            )
        ]
        assert not [n for n in imported if n.split(".")[0] == "streamlit"], module


@pytest.mark.parametrize(
    ("values", "field"),
    [
        ({"flat_regime": 7}, "flat_regime"),
        ({"prob_above": "3"}, "prob_above"),
        ({"covariates": [{"name": "x", "provider": "csv", "series": "../x", "use": []}]}, "covariates"),
    ],
)
def test_st_83_values_that_would_fail_later_are_refused(values: dict[str, object], field: str) -> None:
    """Trading-rule numbers and file names are checked before the fit."""
    form = _required()
    form.values.update(values)
    with pytest.raises(forms.FormError) as caught:
        forms.build_config(form)
    assert field in {e.field for e in caught.value.errors}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("schema_version: 1\ndata: 5", "not a valid configuration|data"),
        ("schema_version: 1\nestimation: {init: 3}", "not a valid configuration|estimation"),
        ("schema_version: 2\ndata: {source: {kind: csv}}", "kind 'provider' only"),
    ],
)
def test_st_83_malformed_yaml_gives_a_message(text: str, message: str) -> None:
    """No file makes the import fail with anything but a `FormError`."""
    with pytest.raises(forms.FormError, match=message):
        forms.from_yaml(text)


def test_st_83_errors_name_provider_fields() -> None:
    """Paths of provider and data errors map to the form."""
    assert forms.field_of("data.provider") == "provider"
    assert forms.field_of("data.primary") == "symbols"
    for name in ("symbols", "start", "end", "interval"):
        assert forms.field_of(f"data.{name}") == name
