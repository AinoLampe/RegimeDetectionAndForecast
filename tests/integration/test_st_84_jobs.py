"""ST-84: background jobs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from regimekit.project import FinanceProject
from regimekit.ui import form as forms
from regimekit.ui import jobs, store, worker
from regimekit.ui.workspace import Workspace
from tests.helpers.ui_fixtures import small_form, upload_data, wait

pytestmark = pytest.mark.finance


def _config(workspace: Workspace, **values: object) -> object:
    """Config."""
    return jobs.for_job(forms.build_config(small_form(**values), cache_dir=workspace.cache), workspace)


def test_st_84_fit_job_equals_finance_project_fit(tmp_path: Path) -> None:
    """ST-84: fit job equals finance project fit."""
    workspace = Workspace.open(tmp_path / "ws")
    upload_data(workspace)
    config = _config(workspace)
    runner = jobs.JobRunner(workspace)
    job = wait(runner.start("fit", {"config_dir": str(workspace.uploads)}, config=config))
    assert job.state == "done", job.log()
    project = FinanceProject(config, config_dir=workspace.uploads, out_dir=tmp_path / "direct")
    fit = project.fit(project.load_data())
    assert job.results()["loglik"] == float(fit.loglik)
    stored = FinanceProject.load(job.path / "model.rkmodel")
    for name, value in fit.params.items():
        np.testing.assert_array_equal(np.asarray(stored.params[name]), np.asarray(value))
    assert job.elapsed > 0
    assert "Fitting the model" in job.log()
    assert store.list_models(workspace) == []


def test_st_84_cancel_stops_the_process_and_one_job_at_a_time(tmp_path: Path) -> None:
    """ST-84: cancel stops the process and one job at a time."""
    workspace = Workspace.open(tmp_path)
    upload_data(workspace)
    runner = jobs.JobRunner(workspace)
    payload = {"config_dir": str(workspace.uploads)}
    job = runner.start("fit", payload, config=_config(workspace, restarts=20, max_iter=1000))
    with pytest.raises(jobs.BusyError):
        runner.start("fit", payload)
    runner.cancel()
    assert job.state == "cancelled"
    assert job.process.poll() is not None
    assert list(workspace.models.iterdir()) == []
    runner.shutdown()


def test_st_84_failures_are_readable_and_keys_are_scrubbed(tmp_path: Path) -> None:
    """ST-84: failures are readable and keys are scrubbed."""
    workspace = Workspace.open(tmp_path)
    runner = jobs.JobRunner(workspace)
    env = {**os.environ, "FRED_API_KEY": "secret-value-123"}
    # no file was uploaded: the csv provider fails
    job = wait(
        runner.start("fit", {"config_dir": str(workspace.uploads)}, config=_config(workspace), env=env)
    )
    assert job.state == "failed"
    error = job.error()
    assert error["type"] == "ProviderError"
    assert error["message"]
    assert "secret-value-123" not in job.log()
    assert jobs.scrub("key=secret-value-123", env) == "key=<FRED_API_KEY>"


def test_st_84_a_dead_worker_is_reported(tmp_path: Path) -> None:
    """ST-84: a dead worker is reported."""
    workspace = Workspace.open(tmp_path)
    runner = jobs.JobRunner(workspace)
    job = runner.start("fit", {"config_dir": str(tmp_path)})
    job.process.kill()
    job.process.wait()
    assert job.state == "failed"
    assert job.error()["type"] == "ProcessError"
    assert job.status() == {}


def test_st_84_the_worker_stops_when_the_app_is_gone(tmp_path: Path) -> None:
    """ST-84: the worker stops when the app is gone."""
    code = "import time; from regimekit.ui.worker import _watch_parent; _watch_parent(); time.sleep(60)"
    process = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE)
    assert process.stdin is not None
    time.sleep(0.5)
    process.stdin.close()
    assert process.wait(timeout=60) == 3


def test_st_84_old_job_folders_are_removed(tmp_path: Path) -> None:
    """ST-84: old job folders are removed."""
    workspace = Workspace.open(tmp_path)
    runner = jobs.JobRunner(workspace)
    runner.cleanup(1)  # nothing there yet
    for i in range(5):
        (workspace.jobs / f"2020-{i}").mkdir(parents=True)
    runner.cleanup(2)
    assert sorted(p.name for p in workspace.jobs.iterdir()) == ["2020-3", "2020-4"]


def test_st_84_a_configuration_error_names_the_path(tmp_path: Path) -> None:
    """ST-84: a configuration error names the path."""
    job = tmp_path / "job"
    job.mkdir()
    (job / "job.json").write_text(json.dumps({"kind": "fit", "workspace": str(tmp_path), "config_dir": "."}))
    (job / "config.yaml").write_text("schema_version: 2\n")
    assert worker.main([str(job)]) == 1
    status = json.loads((job / "status.json").read_text())
    assert status["error"]["type"] == "ConfigError"


def test_st_84_scrubbed_stream_never_writes_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """ST-84: scrubbed stream never writes keys."""
    import io

    monkeypatch.setenv("TIINGO_API_KEY", "token-9999")
    target = io.StringIO()
    stream = worker._Scrubbed(target)
    stream.write("url?token=token-9999")
    stream.flush()
    assert target.getvalue() == "url?token=<TIINGO_API_KEY>"
