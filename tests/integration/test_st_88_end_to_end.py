"""ST-86, ST-87, ST-88: train, backtest, save, predict and save the predictions through the app."""

from __future__ import annotations

import io
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from regimekit.cli import app as cli
from regimekit.project import FinanceProject
from regimekit.ui import launch, store, worker
from regimekit.ui.workspace import Workspace
from tests.helpers.ui_fixtures import csv_bytes, small_form, upload_data, wait

pytestmark = pytest.mark.finance

APP = str(Path(launch.__file__).with_name("app.py"))


def _button(app: AppTest, label: str) -> Any:  # noqa: ANN401
    """Button."""
    return next(b for b in app.button if b.label == label)


def _run_job(app: AppTest, key: str) -> Any:  # noqa: ANN401
    """Run job."""
    job = wait(app.session_state[key])
    assert job.state == "done", job.log()
    app.run()
    assert not app.exception
    return job


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Any]:
    """A workspace with the model `dax`, made by filling the form and pressing the buttons."""
    root = tmp_path_factory.mktemp("app")
    workspace = Workspace.open(root)
    upload_data(workspace)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(launch.WORKSPACE_ENV, str(root))
        app = AppTest.from_file(APP, default_timeout=120)
        app.session_state["form"] = small_form()
        app.run()
        next(b for b in app.button if b.key == "train_1").click().run()
        fit_job = _run_job(app, "fit_job")

        # ST-86: in-sample results without a backtest
        results = fit_job.results()
        metrics = {m.label: m.value for m in app.metric}
        assert metrics["Log-likelihood"] == f"{results['loglik']:.2f}"
        assert metrics["AIC"] == f"{results['aic']:.2f}"
        assert "backtest_job" not in app.session_state
        assert store.list_models(workspace) == []

        _button(app, "Run backtest").click().run()
        _run_job(app, "backtest_job")
        assert any("Scores per horizon" in m.value for m in app.markdown)

        # saving: invalid name, then a good one
        app.text_input(key="model_name").set_value("a/b").run()
        _button(app, "Yes, save").click().run()
        assert "not saved" in app.error[0].value
        assert list(workspace.models.iterdir()) == []
        app.text_input(key="model_name").set_value("dax").run()
        _button(app, "Yes, save").click().run()
        assert "Saved to" in app.success[0].value

        # saving again under the same name needs a confirmation
        del app.session_state["saved"]
        app.run()
        app.text_input(key="model_name").set_value("dax").run()
        before = (workspace.models / "dax.rkmodel" / "manifest.json").read_text()
        _button(app, "Yes, save").click().run()
        assert "already exists" in app.error[0].value
        assert (workspace.models / "dax.rkmodel" / "manifest.json").read_text() == before
        app.checkbox(key="overwrite").check().run()
        _button(app, "Yes, save").click().run()
        assert "saved" in app.session_state

        # "No" writes nothing
        del app.session_state["saved"]
        app.run()
        app.text_input(key="model_name").set_value("other").run()
        _button(app, "No").click().run()
        assert "not saved" in app.info[0].value
        assert [m.name for m in store.list_models(workspace)] == ["dax"]
    return root, fit_job


def _copy(trained: tuple[Path, Any], tmp_path: Path) -> Workspace:
    """Copy."""
    root = tmp_path / "ws"
    shutil.copytree(trained[0], root)
    return Workspace.open(root)


def test_st_86_saved_bundle_loads_and_the_cli_accepts_it(
    trained: tuple[Path, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ST-86: saved bundle loads and the cli accepts it."""
    monkeypatch.chdir(tmp_path)  # the command line writes `runs/` into the working directory
    workspace = _copy(trained, tmp_path)
    bundle = workspace.models / "dax.rkmodel"
    assert FinanceProject.load(bundle).params
    assert (bundle / "backtest" / "report.md").is_file()
    config = workspace.model_data("dax") / "config.yaml"
    result = CliRunner().invoke(cli, ["decode", str(config), "--model", str(bundle)])
    assert result.exit_code == 0, result.output
    [listed] = store.list_models(workspace)
    assert listed.symbols == ("IDX",)
    assert listed.n_states == 2
    assert listed.families == "gbm / negbin"
    assert listed.trained_on.startswith("2021-01")


def test_st_87_predict_select_compare_save_and_download(
    trained: tuple[Path, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ST-87: predict select compare save and download."""
    workspace = _copy(trained, tmp_path)
    shutil.copytree(workspace.models / "dax.rkmodel", workspace.models / "dax copy.rkmodel")
    shutil.copytree(workspace.model_data("dax"), workspace.model_data("dax copy"))
    (workspace.models / "broken.rkmodel").mkdir()
    monkeypatch.setenv(launch.WORKSPACE_ENV, str(workspace.root))
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.sidebar.radio[0].set_value("Prediction").run()
    assert not app.dataframe
    _button(app, "Get predictions").click().run()
    assert list(app.dataframe[0].value["name"]) == ["broken", "dax", "dax copy"]
    assert _button(app, "Start inference").disabled
    app.multiselect(key="p_models").set_value(["dax"]).run()
    assert not _button(app, "Start inference").disabled
    app.checkbox(key="p_all").check().run()
    _button(app, "Start inference").click().run()
    job = _run_job(app, "predict_job")

    results = job.results()["models"]
    assert not results["broken"]["ok"]
    assert results["dax"]["ok"], results["dax"]
    assert results["dax"]["quantiles"] == results["dax copy"]["quantiles"]
    assert any("Comparison" in s.value for s in app.subheader)
    assert any(m.label == "Current regime" for m in app.metric)
    assert list(workspace.predictions.iterdir()) == []  # nothing is saved unless asked
    _button(app, "Save predictions").click().run()
    [folder] = workspace.predictions.iterdir()
    assert sorted(p.name for p in folder.iterdir()) == ["dax", "dax copy"]
    for name in ("forecast.parquet", "forecast.json", "quantiles.csv", "regime_probs.csv"):
        assert (folder / "dax" / name).is_file(), name
    again = store.save_predictions(workspace, job.path, ["dax"])
    assert again != folder
    with zipfile.ZipFile(io.BytesIO(store.zip_predictions(job.path, ["dax"]))) as archive:
        assert "dax/quantiles.csv" in archive.namelist()


def test_st_87_same_numbers_as_the_forecast_command(
    trained: tuple[Path, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ST-87: same numbers as the forecast command."""
    monkeypatch.chdir(tmp_path)
    workspace = _copy(trained, tmp_path)
    bundle = workspace.models / "dax.rkmodel"
    job = tmp_path / "job"
    job.mkdir()
    request = {"kind": "predict", "workspace": str(workspace.root), "models": [str(bundle)]}
    (job / "job.json").write_text(json.dumps(request))
    assert worker.main([str(job)]) == 0
    config = workspace.model_data("dax") / "config.yaml"
    result = CliRunner().invoke(cli, ["forecast", str(config), "--model", str(bundle)])
    assert result.exit_code == 0, result.output
    mine = pd.read_parquet(job / "out" / "dax" / "forecast.parquet")
    theirs = pd.read_parquet(tmp_path / "runs" / "ui_model" / "forecast.parquet")
    pd.testing.assert_frame_equal(mine, theirs, check_exact=True)


def test_st_87_optional_settings_and_new_data(
    trained: tuple[Path, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ST-87: optional settings and new data."""
    workspace = _copy(trained, tmp_path)
    monkeypatch.setenv(launch.WORKSPACE_ENV, str(workspace.root))
    prices, _ = csv_bytes()
    frame = pd.read_csv(io.BytesIO(prices))
    last = pd.Timestamp(frame["time"].iloc[-1])
    extra = pd.DataFrame(
        {"time": pd.bdate_range(last, periods=4)[1:].strftime("%Y-%m-%d"), "close": frame["close"].iloc[-1]}
    )
    newer = io.BytesIO(pd.concat([frame, extra]).to_csv(index=False).encode())
    newer.name = "IDX.csv"  # type: ignore[misc]
    bad = io.BytesIO(b"a,b\n1,2\n")
    bad.name = "BAD.csv"  # type: ignore[misc]
    monkeypatch.setattr(st, "file_uploader", lambda label, key, **kwargs: {"p_files": [newer, bad]}.get(key))
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.sidebar.radio[0].set_value("Prediction").run()
    assert "BAD.csv" in app.error[0].value
    app.number_input(key="p_horizon").set_value(3).run()
    app.number_input(key="p_n_sim").set_value(100).run()
    _button(app, "Get predictions").click().run()
    app.multiselect(key="p_models").set_value(["dax"]).run()
    _button(app, "Start inference").click().run()
    result = _run_job(app, "predict_job").results()["models"]["dax"]
    assert result["ok"], result
    assert result["horizon"] == 3
    assert result["data_date"] >= extra["time"].iloc[0]  # the VIX file ends earlier and is forward-filled

    app.date_input(key="p_end").set_value("2022-06-30").run()
    _button(app, "Start inference").click().run()
    result = _run_job(app, "predict_job").results()["models"]["dax"]
    assert result["ok"], result
    assert result["data_date"] <= "2022-06-30"
    assert any("preparation statistics" in w for w in result["warnings"]), result["warnings"]


def test_st_87_a_model_without_its_files_fails_alone(trained: tuple[Path, Any], tmp_path: Path) -> None:
    """ST-87: a model without its files fails alone."""
    workspace = _copy(trained, tmp_path)
    shutil.rmtree(workspace.model_data("dax"))
    job = tmp_path / "job"
    job.mkdir()
    request = {
        "kind": "predict",
        "workspace": str(workspace.root),
        "models": [str(workspace.models / "dax.rkmodel")],
    }
    (job / "job.json").write_text(json.dumps(request))
    assert worker.main([str(job)]) == 0
    result = json.loads((job / "results.json").read_text())["models"]["dax"]
    assert not result["ok"]
    assert "not available" in result["error"]["message"]


@pytest.mark.parametrize("name", ["uploads", "jobs", "cache", "models"])
def test_st_86_a_model_name_cannot_replace_an_app_folder(
    trained: tuple[Path, Any], tmp_path: Path, name: str
) -> None:
    """A model called like a folder of the app leaves that folder alone."""
    workspace = _copy(trained, tmp_path)
    keep = workspace.data / name / "keep.txt"
    keep.parent.mkdir(parents=True, exist_ok=True)
    keep.write_text("x")
    store.save_model(workspace, trained[1].path, name)
    assert keep.is_file()
    assert (workspace.model_data(name) / "IDX.csv").is_file()


def test_st_86_the_saved_data_is_the_fitted_data(trained: tuple[Path, Any], tmp_path: Path) -> None:
    """A later upload of the same file name does not change what is saved with the model."""
    workspace = _copy(trained, tmp_path)
    fitted = (trained[1].path / "inputs" / "IDX.csv").read_bytes()
    (workspace.uploads / "IDX.csv").write_text("time,close\n2020-01-01,1\n2020-01-02,2\n")
    store.save_model(workspace, trained[1].path, "later")
    assert (workspace.model_data("later") / "IDX.csv").read_bytes() == fitted


def test_st_86_jobs_run_in_process_too(trained: tuple[Path, Any], tmp_path: Path) -> None:
    """The worker code in this process (the subprocess is not measured by coverage)."""
    fit_job = tmp_path / "fit"
    shutil.copytree(trained[1].path, fit_job)
    for name in ("status.json", "results.json"):
        (fit_job / name).unlink()
    assert worker.main([str(fit_job)]) == 0, (fit_job / "status.json").read_text()
    assert json.loads((fit_job / "results.json").read_text())["loglik"] == trained[1].results()["loglik"]
    backtest = tmp_path / "backtest"
    backtest.mkdir()
    shutil.copyfile(fit_job / "config.yaml", backtest / "config.yaml")
    request = json.loads((fit_job / "job.json").read_text()) | {"kind": "backtest"}
    (backtest / "job.json").write_text(json.dumps(request))
    assert worker.main([str(backtest)]) == 0, (backtest / "status.json").read_text()
    assert json.loads((backtest / "results.json").read_text())["summary"]
