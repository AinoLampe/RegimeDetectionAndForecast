"""Offline data, forms and jobs for the tests of the app (ST-82 ... ST-88)."""

from __future__ import annotations

import time
from typing import Any

from regimekit.presets.fixtures import dax_3state_fixture
from regimekit.ui import form as forms
from regimekit.ui import store
from regimekit.ui.jobs import Job
from regimekit.ui.workspace import Workspace


def csv_bytes() -> tuple[bytes, bytes]:
    """An index (`time,close`) and a VIX-like series (`time,value`) as CSV files."""
    fixture = dax_3state_fixture(0)
    prices = fixture["data/SYNTH_INDEX.csv"].to_csv(index=False).encode()
    series = fixture["data/SYNTH_VIX.csv"].rename(columns={"vix": "value"}).to_csv(index=False).encode()
    return prices, series


def upload_data(workspace: Workspace) -> None:
    """Store the two files as `IDX` and `VIX`."""
    prices, series = csv_bytes()
    store.store_csv(workspace, "IDX", prices, series=False, adjusted=False)
    store.store_csv(workspace, "VIX", series, series=True, adjusted=False)


VIX_ROW: dict[str, Any] = {
    "name": "vix",
    "provider": "csv",
    "series": "VIX",
    "transform": ["log"],
    "lag": 1,
    "missing": "ffill",
    "max_staleness": 5,
    "use": ["transition", "duration"],
}


def small_form(**values: Any) -> forms.Form:  # noqa: ANN401
    """A two-regime model on the CSV files, small enough for tests."""
    form = forms.Form()
    form.values.update(
        provider="csv",
        adjusted=False,
        symbols="IDX",
        start="2021-01-01",
        emission="gbm",
        duration="negbin",
        covariates=[dict(VIX_ROW)],
        restarts=1,
        max_iter=40,
        d_max=80,
        n_sim=200,
        initial_train="2",
        refit_every=200,
        horizon=5,
        backtest_horizons="1, 5",
    )
    form.values.update(values)
    form.set_n_states(2)
    return form


def wait(job: Job, timeout: float = 600.0) -> Job:
    """Wait until the job has ended."""
    end = time.monotonic() + timeout
    while job.state == "running":
        assert time.monotonic() < end, f"job still running:\n{job.log()}"
        time.sleep(0.5)
    return job
