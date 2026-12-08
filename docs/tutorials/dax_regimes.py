"""Tutorial: market regimes of a DAX-like index with `regimekit` on top of `hsmmkit` (E17-T05).

The script runs offline, end to end, on the synthetic look-alike data that ships with the finance presets
(no provider data is committed or downloaded). It is executed in CI (`tests/integration/test_e17_t05_tutorial.py`)
and asserts the key outputs, so it cannot silently rot. Run it yourself with::

    uv run python docs/tutorials/dax_regimes.py [workdir]

Steps (each is one function; `main` calls them in order and returns the numbers it asserted):

1. `write_preset`   `hsmmkit presets write finance/dax_3state_gbm_nb`: the preset ships with `regimekit`.
2. `fit_decode`     fit the 3-regime GBM / negative-binomial model, decode it, check the turbulent regime.
3. `forecast_fan`   a 20-day Monte-Carlo forecast and its fan chart (`hsmmkit.plot`).
4. `grid_over_r`    `compare --grid` over the negative-binomial shape `r` (grid model selection).
5. `stream_alert`   the last 200 days through the online filter, with an alert on the turbulent regime.
6. `finance_backtest`  the finance commands: `fetch` (csv provider), walk-forward backtest with `regime_long_flat`.
7. `two_index`      two correlated indices with a full covariance per regime (`gbm`, `covariance: full`).

Everything the preset leaves to the application (providers, the trading clock, strategies) is what
`regimekit` registers as an `hsmmkit` plug-in; the generic steps use only the `hsmmkit` CLI and API.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]
PRESET = "finance/dax_3state_gbm_nb"
TURBULENT = 2  # the highest-volatility regime (`sigma` is constrained to be increasing)
# Documented range of the turbulent regime's occupancy in the preset's synthetic fixture (true share about 0.2
# in the 3-year sample; the fitted Viterbi path must land in the same range).
TURBULENT_OCCUPANCY = (0.10, 0.40)
TUTORIAL_SEED = 42

_yaml = YAML(typ="safe")
_yaml.default_flow_style = False


def _merge(target: dict[str, Any], updates: dict[str, Any]) -> None:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = value


def _edit(source: Path, target: Path, updates: dict[str, Any]) -> Path:
    """Copy a YAML config applying nested `updates` (the tutorial's cheap estimation settings)."""
    cfg = _yaml.load(source.read_text(encoding="utf-8"))
    _merge(cfg, updates)
    with target.open("w", encoding="utf-8") as fh:
        _yaml.dump(cfg, fh)
    return target


def _cli(program: str, *args: str, cwd: Path, stdin: str | None = None) -> str:
    """Run `hsmmkit ...` / `regimekit ...` as a subprocess; returns stdout, raises with stderr on failure."""
    module = "regimekit.cli" if program == "regimekit" else "hsmmkit.cli.app"
    cmd = [sys.executable, "-c", f"from {module} import main; main()", *args]
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, input=stdin, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"{program} {' '.join(args)} failed ({res.returncode}):\n{res.stderr[-2000:]}")
    return res.stdout


# -- 1 -------------------------------------------------------------------------------------------------------


def write_preset(work: Path) -> Path:
    """Write the preset (config + synthetic csv fixtures) and a cheap tutorial copy of it."""
    _cli("hsmmkit", "presets", "write", PRESET, str(work), cwd=work)
    preset = work / "dax_3state_gbm_nb.yaml"
    assert preset.is_file() and (work / "data" / "SYNTH_INDEX.csv").is_file()
    return _edit(
        preset,
        work / "tutorial.yaml",
        {
            "project": {"seed": TUTORIAL_SEED, "output_dir": str(work / "runs")},
            "estimation": {"restarts": 2, "max_iter": 300, "std_errors": False},
            "forecast": {"horizon": 20, "n_sim": 1000},
        },
    )


# -- 2 -------------------------------------------------------------------------------------------------------


def fit_decode(config: Path) -> tuple[Any, Any, Any, Any, float]:
    """Fit and decode; returns `(project, fit, data, posterior, turbulent occupancy)`."""
    from hsmmkit import Project

    project = Project.from_yaml(config, offline=True)
    data = project.load_data()
    fit = project.fit(data)
    post = project.decode(fit, data)
    path = np.asarray(post.viterbi)
    occupancy = float(np.mean(path == TURBULENT))
    lo, hi = TURBULENT_OCCUPANCY
    assert lo <= occupancy <= hi, (
        f"turbulent-regime occupancy {occupancy:.3f} outside the documented {lo}-{hi}"
    )
    sigma = np.asarray(fit.params["emission.sigma"])
    assert np.all(np.diff(sigma) > 0), "sigma is constrained to be increasing"
    assert 0.25 < sigma[TURBULENT] < 0.45, f"turbulent volatility {sigma[TURBULENT]:.3f} (true 0.35)"
    assert 0.08 < sigma[0] < 0.17, f"calm volatility {sigma[0]:.3f} (true 0.12)"
    return project, fit, data, post, occupancy


# -- 3 -------------------------------------------------------------------------------------------------------


def forecast_fan(project: Any, fit: Any, data: Any, post: Any, work: Path) -> Path:
    """Forecast 20 days ahead; draw the regime bands and the fan chart with `hsmmkit.plot`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hsmmkit.plot import forecast, regimes

    fc = project.forecast(fit, data, horizon=20, n_sim=1000)
    assert fc.samples is not None and fc.samples.shape[1] == 20
    quantiles = np.asarray(fc.quantiles) if hasattr(fc, "quantiles") else None
    assert np.all(np.isfinite(np.asarray(fc.samples)))
    if quantiles is not None:
        assert np.all(np.diff(quantiles, axis=-1) >= -1e-12), "quantile levels must be ordered"
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), constrained_layout=True)
    # `regimes.segments` / `regimes.observations` fail on datetime axes in hsmmkit 0.5.0 (see STATUS); the
    # smoothed probabilities show the same regimes.
    regimes.probabilities(post, kind="smoothed", ax=axes[0])
    axes[0].set_title("Smoothed regime probabilities")
    forecast.fan(fc, ax=axes[1])
    axes[1].set_title("20-day forecast of the log return")
    out = work / "forecast_fan.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    assert out.stat().st_size > 10_000
    return out


# -- 4 -------------------------------------------------------------------------------------------------------


def grid_over_r(config: Path, work: Path) -> pd.DataFrame:
    """Grid model selection over the negative-binomial shape `r` (`hsmmkit compare --grid`)."""
    grid_cfg = _edit(
        config,
        work / "grid.yaml",
        {
            "estimation": {"restarts": 1, "max_iter": 200},
            "evaluation": {"grid": {"r": [[1, 1, 1], [3, 3, 2]]}},
        },
    )
    _cli(
        "hsmmkit", "--offline", "--out", str(work / "grid_out"), "compare", "--grid", str(grid_cfg), cwd=work
    )
    files = list((work / "grid_out").rglob("grid.parquet"))
    assert len(files) == 1, "compare --grid writes grid.parquet"
    table = pd.read_parquet(files[0])
    assert len(table) == 2, f"one row per grid cell, got {len(table)}"
    assert np.all(np.isfinite(table["loglik"].to_numpy(dtype=float)))
    return table


# -- 5 -------------------------------------------------------------------------------------------------------


def stream_alert(project: Any, config: Path, fit: Any, work: Path) -> list[dict[str, Any]]:
    """Stream the last 200 days through the online filter; returns the alert events.

    The online filter reads already-transformed observations (log-returns), so the stream configuration
    differs from the fit configuration in `data.preparation.observation_transform: identity` only. The
    covariate columns are raw (`vix`, `spread`); the filter applies the fitted transforms itself.
    """
    index = pd.read_csv(work / "data" / "SYNTH_INDEX.csv")
    vix = pd.read_csv(work / "data" / "SYNTH_VIX.csv")
    spread = pd.read_csv(work / "data" / "SYNTH_SPREAD.csv")
    rows = pd.DataFrame(
        {
            "time": index["time"],
            "close": np.log(index["close"]).diff(),
            "vix": vix["vix"],
            "spread": spread["spread"],
        }
    ).dropna()
    last = rows.tail(200)
    stream_in = work / "last200.csv"
    last.to_csv(stream_in, index=False)
    stream_cfg = _edit(
        config,
        work / "stream.yaml",
        {
            "data": {"preparation": {"observation_transform": "identity"}},
            "online": {"alerts": [{"name": "turbulent", "regime": TURBULENT, "p_on": 0.6, "p_off": 0.4}]},
        },
    )
    bundle = work / "dax.hsmm"
    project.save(fit, bundle)
    out = _cli(
        "hsmmkit", "--offline", "stream", str(stream_cfg), "--model", str(bundle), "--input", str(stream_in),
        cwd=work,
    )  # fmt: skip
    lines = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    # one JSON line per row; the first row only warms up the lagged covariates and emits nothing
    assert len(lines) == 199, f"expected 199 lines for 200 rows, got {len(lines)}"
    filtered = np.array([line["filtered"] for line in lines if line.get("filtered") is not None])
    assert np.allclose(filtered.sum(axis=1), 1.0, atol=1e-9)
    events = [e for line in lines for e in line.get("events", [])]
    assert events, "the turbulent regime raises at least one alert in the last 200 days of the fixture"
    assert {e["rule"] for e in events} == {"turbulent"} and {e["regime"] for e in events} == {TURBULENT}
    return events


# -- 6 -------------------------------------------------------------------------------------------------------


def finance_backtest(work: Path) -> dict[str, float]:
    """The finance application's commands: provider fetch (csv), fit, walk-forward backtest with a strategy."""
    sys.path.insert(0, str(ROOT))
    from examples.synthetic import write_offline_project
    from regimekit.project import FinanceProject

    example = ROOT / "examples" / "configs" / "dax_3state_gbm_nb.yaml"
    fin = work / "finance"
    config = write_offline_project(fin, example)
    out = fin / "runs"
    for flags, command in (((), "fetch"), (("--offline",), "fit"), (("--offline",), "backtest")):
        _cli("regimekit", "--out", str(out), *flags, command, str(config), cwd=fin)
    assert (out / "quality.json").is_file(), "fetch writes the data-quality report"
    project = FinanceProject.from_yaml(config, out_dir=out, offline=True)
    metrics = pd.read_parquet(out / "backtest_metrics.parquet")
    trace = pd.read_parquet(out / "strategy.parquet")
    assert {"sharpe", "max_drawdown"} <= set(metrics["metric"]), sorted(set(metrics["metric"]))
    assert set(np.unique(trace["position"])) <= {0.0, 1.0}, "regime_long_flat holds 0 or 1"
    assert np.all(np.isfinite(trace["equity"])) and trace["equity"].iloc[-1] > 0
    assert project.config.evaluation.strategy is not None
    summary = metrics[metrics["metric"] == "sharpe"]["value"]
    return {"folds": float(trace["fold"].nunique()), "sharpe_mean": float(summary.mean())}


# -- 7 -------------------------------------------------------------------------------------------------------


def two_index(work: Path) -> np.ndarray:
    """Two correlated indices, one shared regime process, a full covariance per regime."""
    sys.path.insert(0, str(ROOT))
    from examples.synthetic import TWO_INDEX_RHO, write_two_index_project
    from regimekit.project import FinanceProject

    example = ROOT / "examples" / "configs" / "two_index_full_cov.yaml"
    two = work / "two_index"
    config = write_two_index_project(two, example, years=3.0, overrides={"estimation": {"restarts": 2}})
    project = FinanceProject.from_yaml(config, out_dir=two / "runs", offline=False)
    data = project.fetch()
    fit = project.fit(data)
    chol = np.asarray(fit.params["emission.chol"])  # (N, 3): packed lower triangle [l00, l10, l11]
    cov = np.zeros((chol.shape[0], 2, 2))
    for i, (l00, l10, l11) in enumerate(chol):
        factor = np.array([[l00, 0.0], [l10, l11]])
        cov[i] = factor @ factor.T
    order = np.argsort(np.sqrt(cov[:, 0, 0]))  # calm regime first
    rho = np.array([cov[i, 0, 1] / np.sqrt(cov[i, 0, 0] * cov[i, 1, 1]) for i in order])
    for fitted, true in zip(rho, TWO_INDEX_RHO, strict=True):
        assert abs(fitted - true) < 0.2, f"fitted correlation {fitted:.2f} vs true {true}"
    return rho


# -- main ----------------------------------------------------------------------------------------------------


def main(workdir: Path | None = None) -> dict[str, Any]:
    """Run every step in `workdir` (a temporary directory by default); returns the asserted key numbers."""
    work = Path(workdir) if workdir is not None else Path(tempfile.mkdtemp(prefix="regimekit_tutorial_"))
    work.mkdir(parents=True, exist_ok=True)
    previous = Path.cwd()
    os.chdir(work)  # the preset's csv paths (`data/SYNTH_INDEX.csv`) are relative to the working directory
    try:
        return _run(work)
    finally:
        os.chdir(previous)


def _run(work: Path) -> dict[str, Any]:
    result: dict[str, Any] = {}
    start = time.perf_counter()

    def step(name: str) -> None:
        print(f"[{time.perf_counter() - start:7.1f}s] {name}", flush=True)

    step("1/7 write the finance/dax_3state_gbm_nb preset")
    config = write_preset(work)
    step("2/7 fit and decode")
    project, fit, data, post, occupancy = fit_decode(config)
    result["turbulent_occupancy"] = occupancy
    step("3/7 forecast and fan chart")
    result["fan_chart"] = forecast_fan(project, fit, data, post, work)
    step("4/7 grid over r")
    result["grid_rows"] = len(grid_over_r(config, work))
    step("5/7 online stream with alert")
    result["alerts"] = len(stream_alert(project, config, fit, work))
    step("6/7 finance backtest with regime_long_flat")
    result["backtest"] = finance_backtest(work)
    step("7/7 two correlated indices")
    result["two_index_rho"] = two_index(work).tolist()
    step("done")
    return result


if __name__ == "__main__":
    print(main(Path(sys.argv[1]) if len(sys.argv) > 1 else None))
