"""ST-85: the two Training Mode pages."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from regimekit.ui import form as forms
from regimekit.ui import launch
from regimekit.ui.workspace import Workspace
from tests.helpers.ui_fixtures import VIX_ROW, csv_bytes, small_form, upload_data

pytestmark = pytest.mark.finance

APP = str(Path(launch.__file__).with_name("app.py"))


@pytest.fixture
def at(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    """The app on an empty workspace."""
    monkeypatch.setenv(launch.WORKSPACE_ENV, str(tmp_path))
    return AppTest.from_file(APP, default_timeout=120).run()


def _button(app: AppTest, key: str | None = None, label: str | None = None) -> Any:  # noqa: ANN401
    """Button."""
    return next(b for b in app.button if (key and b.key == key) or (label and b.label == label))


@pytest.mark.parametrize("key", ["train_1", "train_2"])
def test_st_85_both_buttons_refuse_an_empty_form(at: AppTest, key: str) -> None:
    """ST-85: both buttons refuse an empty form."""
    _button(at, key=key).click().run()
    assert not at.exception
    assert "fit_job" not in at.session_state
    errors = " ".join(e.value for e in at.error)
    for label in forms.REQUIRED.values():
        assert f"{label} is required" in errors


def test_st_85_required_fields_are_marked_and_defaults_prefilled(at: AppTest) -> None:
    """ST-85: required fields are marked and defaults prefilled."""
    assert at.selectbox(key="w_emission").label.endswith("*")
    assert at.text_input(key="w_symbols").label.endswith("*")
    at.selectbox(key="w_n_states").set_value(3).run()
    at.selectbox(key="w_emission").set_value("gbm").run()
    at.selectbox(key="w_duration").set_value("negbin").run()
    assert at.text_input(key="w_gbm_sigma").value == "0.12, 0.18, 0.35"
    assert at.text_input(key="w_r").value == "3, 3, 2"
    at.selectbox(key="w_n_states").set_value(2).run()
    assert at.text_input(key="w_gbm_sigma").value == "0.12, 0.3"
    assert at.number_input(key="w_restarts").value == 8


def test_st_85_values_survive_a_mode_switch(at: AppTest) -> None:
    """ST-85: values survive a mode switch."""
    at.text_input(key="w_symbols").set_value("^GSPC").run()
    at.date_input(key="w_start").set_value("2015-03-02").run()
    at.number_input(key="w_seed").set_value(7).run()
    at.sidebar.radio[0].set_value("Prediction").run()
    at.sidebar.radio[0].set_value("Training").run()
    assert at.text_input(key="w_symbols").value == "^GSPC"
    assert str(at.date_input(key="w_start").value) == "2015-03-02"
    assert at.number_input(key="w_seed").value == 7


def test_st_85_errors_follow_the_entries(at: AppTest) -> None:
    """ST-85: errors follow the entries."""
    _button(at, key="train_1").click().run()
    at.text_input(key="w_symbols").set_value("^GSPC").run()
    assert "Ticker symbols is required" not in " ".join(e.value for e in at.error)


def _with_form(form: forms.Form) -> AppTest:
    """With form."""
    app = AppTest.from_file(APP, default_timeout=120)
    app.session_state["form"] = form
    return app.run()


@pytest.mark.parametrize(("values", "expected"), [({"covariates": []}, "IDX.csv"), ({}, "IDX.csv, VIX.csv")])
def test_st_85_missing_csv_files_are_reported(at: AppTest, values: dict[str, Any], expected: str) -> None:
    """ST-85: missing csv files are reported."""
    del at  # sets the app folder
    app = _with_form(small_form(**values))
    _button(app, key="train_1").click().run()
    assert f"upload the file(s) {expected}" in " ".join(e.value for e in app.error)
    assert "fit_job" not in app.session_state


def test_st_85_a_value_typed_just_before_the_click_counts(at: AppTest) -> None:
    """ST-85: a value typed just before the click counts."""
    del at
    app = _with_form(small_form(covariates=[]))
    app.text_input(key="w_symbols").set_value("OTHER")
    _button(app, key="train_1").click().run()
    assert "upload the file(s) OTHER.csv" in " ".join(e.value for e in app.error)


def test_st_85_covariates_can_be_added_edited_and_removed(at: AppTest) -> None:
    """ST-85: covariates can be added edited and removed."""
    _button(at, label="Add VIX and term spread (FRED)").click().run()
    assert [r["series"] for r in at.session_state["form"].values["covariates"]] == ["VIXCLS", "T10Y2Y"]
    at.text_input(key="cov_0_name").set_value("vix").run()
    assert at.session_state["form"].values["covariates"][0]["name"] == "vix"
    at.button(key="cov_0_remove").click().run()
    assert [r["series"] for r in at.session_state["form"].values["covariates"]] == ["T10Y2Y"]
    _button(at, label="Add covariate").click().run()
    assert len(at.session_state["form"].values["covariates"]) == 2
    assert not at.exception


def test_st_85_strategy_fields(at: AppTest) -> None:
    """ST-85: strategy fields."""
    at.selectbox(key="w_strategy").set_value("regime_target_vol").run()
    assert at.text_input(key="w_target_vol").value == "0.15"
    at.selectbox(key="w_strategy").set_value("none").run()
    assert not at.exception


def test_st_85_yaml_load_and_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ST-85: yaml load and download."""
    monkeypatch.setenv(launch.WORKSPACE_ENV, str(tmp_path))
    yaml = forms.to_yaml(forms.build_config(small_form()))
    files: dict[str, Any] = {"yaml_file": io.BytesIO(yaml.encode())}
    monkeypatch.setattr(st, "file_uploader", lambda label, key, **kwargs: files.get(key))
    app = AppTest.from_file(APP, default_timeout=120).run()
    _button(app, label="Load this file").click().run()
    assert app.text_input(key="w_symbols").value == "IDX"
    assert app.selectbox(key="w_n_states").value == 2
    assert not app.exception
    files["yaml_file"] = io.BytesIO(b"a: [")
    _button(app, label="Load this file").click().run()
    assert "cannot read the YAML file" in " ".join(e.value for e in app.error)


def test_st_85_csv_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ST-85: csv upload."""
    monkeypatch.setenv(launch.WORKSPACE_ENV, str(tmp_path))
    prices, series = csv_bytes()

    def upload(name: str, content: bytes) -> io.BytesIO:
        """Upload."""
        file = io.BytesIO(content)
        file.name = name  # type: ignore[misc]
        return file

    files = {
        "upload_prices": [upload("IDX.csv", prices), upload("BAD.csv", b"a,b\n1,2\n")],
        "upload_series": [upload("VIX.csv", series)],
    }
    monkeypatch.setattr(st, "file_uploader", lambda label, key, **kwargs: files.get(key))
    app = AppTest.from_file(APP, default_timeout=120)
    app.session_state["form"] = small_form(covariates=[dict(VIX_ROW)])
    app.run()
    assert [s.value.split(":")[0] for s in app.success] == ["IDX", "VIX"]
    assert "BAD.csv" in app.error[0].value
    assert (tmp_path / "data" / "uploads" / "VIX.csv").is_file()


def test_st_85_a_second_job_is_refused_and_cancel_works(at: AppTest, tmp_path: Path) -> None:
    """ST-85: a second job is refused and cancel works."""
    del at
    upload_data(Workspace.open(tmp_path))
    app = _with_form(small_form(restarts=20, max_iter=1000))
    _button(app, key="train_1").click().run()
    job = app.session_state["fit_job"]
    assert job.state == "running"
    assert app.info[0].value.startswith("Running")
    _button(app, key="train_2").click().run()
    assert "another job is still running" in " ".join(w.value for w in app.warning)
    _button(app, label="Cancel").click().run()
    assert job.state == "cancelled"
    assert "Cancelled" in " ".join(w.value for w in app.warning)


def test_st_85_loading_yaml_replaces_existing_covariate_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rows of the imported file win over the rows that were on the page."""
    monkeypatch.setenv(launch.WORKSPACE_ENV, str(tmp_path))
    yaml = forms.to_yaml(forms.build_config(small_form()))
    files: dict[str, Any] = {"yaml_file": io.BytesIO(yaml.encode())}
    monkeypatch.setattr(st, "file_uploader", lambda label, key, **kwargs: files.get(key))
    old = {**VIX_ROW, "name": "old", "series": "OLD"}
    app = _with_form(small_form(covariates=[old]))
    _button(app, label="Load this file").click().run()
    app.run()
    assert [r["series"] for r in app.session_state["form"].values["covariates"]] == ["VIX"]
    assert app.text_input(key="cov_0_series").value == "VIX"


def test_st_85_a_new_session_sees_and_cancels_the_running_job(at: AppTest, tmp_path: Path) -> None:
    """After a reload the sidebar still shows the job and can stop it."""
    del at
    upload_data(Workspace.open(tmp_path))
    first = _with_form(small_form(restarts=20, max_iter=1000))
    _button(first, key="train_1").click().run()
    job = first.session_state["fit_job"]
    second = AppTest.from_file(APP, default_timeout=120).run()
    assert second.session_state["fit_job"] is job
    _button(second, key="sidebar_cancel").click().run()
    assert job.state == "cancelled"
