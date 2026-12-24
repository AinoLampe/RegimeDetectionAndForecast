"""The job process: `python -m regimekit.ui.worker <job folder>` (ST-84, ST-86, ST-87).

It runs `FinanceProject` operations and writes JSON, parquet, CSV and PNG files into the job folder. It
computes nothing of its own: every number comes from the library.
"""

from __future__ import annotations

import io
import json
import os
import sys
import threading
import traceback
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from regimekit.ui.jobs import scrub


class _Scrubbed(io.TextIOBase):
    """A text stream that never writes an API key."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream

    def write(self, text: str) -> int:
        self._stream.write(scrub(text))
        return len(text)

    def flush(self) -> None:
        self._stream.flush()


def _watch_parent() -> None:
    """Stop when standard input closes: the app is gone."""

    def wait() -> None:
        try:
            while os.read(0, 4096):
                pass
        except OSError:
            pass
        os._exit(3)

    threading.Thread(target=wait, daemon=True).start()


def _say(message: str) -> None:
    print(message, flush=True)


def _write_json(path: Path, content: Any) -> None:  # noqa: ANN401
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, indent=2, default=_jsonable), encoding="utf-8")
    tmp.replace(path)


def _jsonable(value: Any) -> Any:  # noqa: ANN401
    import numpy as np

    if hasattr(value, "__array__"):
        return np.asarray(value).tolist()
    return str(value)


def _records(frame: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    """Table rows as strict JSON (`NaN` becomes `null`)."""
    return list(json.loads(frame.to_json(orient="records", date_format="iso", double_precision=15)))


def _load_config(job: Path) -> Any:  # noqa: ANN401
    from hsmmkit.config.yaml_io import load_config

    from regimekit.config import FinanceConfig

    return load_config(job / "config.yaml", FinanceConfig)


def _finite(value: float) -> float | None:
    import math

    return value if math.isfinite(value) else None


# --- fit -----------------------------------------------------------------------------------------------


def _parameters(fit: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    """Every parameter entry `name, index, value, se`."""
    import numpy as np

    rows = []
    errors = fit.std_errors or {}
    for name, array in fit.params.items():
        values = np.asarray(array)
        se = None if name not in errors else np.asarray(errors[name])
        for index in np.ndindex(values.shape):
            rows.append(
                {
                    "parameter": name,
                    "index": ", ".join(str(i) for i in index),
                    "value": _finite(float(values[index])),
                    "std. error": None
                    if se is None or se.shape != values.shape
                    else _finite(float(se[index])),
                }
            )
    return rows


def _transition(fit: Any, data: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    """Jump probabilities between regimes, at average covariate values."""
    import jax.numpy as jnp
    import numpy as np
    from hsmmkit.model.transition import build_memory_layout

    spec = fit.spec
    memory = build_memory_layout(spec.n_states, spec.order, getattr(spec.transition, "topology", None))
    cov = data.cov_transition
    z = None if cov is None or cov.shape[1] == 0 else jnp.zeros(cov.shape[1])
    probs = np.asarray(spec.transition.jump_probs_t(fit.params, z, memory))
    rows = []
    for r, history in enumerate(np.asarray(memory.tuples)):
        row: dict[str, Any] = {"leaving": " → ".join(f"regime {int(i)}" for i in history)}
        row.update({f"to regime {j}": float(probs[r, j]) for j in range(spec.n_states)})
        rows.append(row)
    return rows


def _fit_warnings(fit: Any, data: Any, config: Any, caught: list[str]) -> list[str]:  # noqa: ANN401
    """Configuration, fit and diagnostic warnings."""
    from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
    from hsmmkit.engine.explicit_duration import ExplicitDurationEngine
    from hsmmkit.estimation.report import diagnose
    from hsmmkit.statespace.builders import build_expanded, build_explicit
    from hsmmkit.utils.errors import HsmmkitError

    out = [*config.warnings, *caught]
    if not fit.converged:
        out.append("the optimizer did not converge: consider more iterations or restarts")
    spec = fit.spec
    explicit = spec.engine == "explicit"
    engine = (
        ExplicitDurationEngine(chunk_size=config.estimation.chunk_size)
        if explicit
        else ExpandedHMMEngine(parallel_scan=config.estimation.parallel_scan)
    )
    try:
        space = build_explicit(spec) if explicit else build_expanded(spec)
        for name, entry in diagnose(fit, spec, space, engine, data).items():
            if isinstance(entry, dict) and entry.get("warning"):
                out.append(f"{name}: {entry['warning']}")
    except HsmmkitError as exc:
        out.append(f"diagnostics unavailable: {exc}")
    return list(dict.fromkeys(out))


def run_fit(job: Path, request: dict[str, Any], caught: list[str]) -> None:
    """Fetch, prepare, fit and decode; write the bundle, the prepared data, tables and charts."""
    import numpy as np
    from hsmmkit.persistence.results import write_prepared

    from regimekit.project import FinanceProject
    from regimekit.ui.charts import fit_charts

    config = _load_config(job)
    project = FinanceProject(config, config_dir=request["config_dir"], out_dir=job / "out")
    _say("Loading and preparing the data")
    data = project.load_data()
    _say(f"Fitting the model on {len(data.times)} observations")
    fit = project.fit(data)
    _say("Computing results")
    project.save(fit, job / "model.rkmodel", data)
    write_prepared(data, job / "prepared.parquet")
    post = project.decode(fit, data)

    spec = fit.spec
    smoothed = np.asarray(post.smoothed)
    sojourn = np.asarray(spec.duration.mean_sojourn(fit.params, data.nominal_dt)) / data.nominal_dt
    regimes = [
        {
            "regime": k,
            "share of time": float(smoothed[:, k].mean()),
            "segments": sum(1 for _, _, r in post.segments if r == k),
            "mean sojourn (steps)": _finite(float(np.ravel(sojourn)[k])),
            "current probability": float(np.asarray(post.filtered)[-1, k]),
        }
        for k in range(spec.n_states)
    ]
    assert project.last_fetched is not None
    charts = fit_charts(job, fit, data, post, project.last_fetched.obs, list(config.data.primary.symbols))
    quality = None if project.last_quality is None else json.loads(project.last_quality.to_json())
    _write_json(
        job / "results.json",
        {
            "loglik": float(fit.loglik),
            "aic": float(post.aic),
            "bic": float(post.bic),
            "icl": float(post.icl),
            "converged": bool(fit.converged),
            "n_iter": int(fit.n_iter),
            "rows": len(data.times),
            "first": str(data.times[0])[:10],
            "last": str(data.times[-1])[:10],
            "restarts": _records(fit.restarts),
            "regimes": regimes,
            "transition": _transition(fit, data),
            "parameters": _parameters(fit),
            "quality": quality,
            "warnings": _fit_warnings(fit, data, config, caught),
            "charts": charts,
        },
    )


# --- backtest ---------------------------------------------------------------------------------------------


def run_backtest(job: Path, request: dict[str, Any], caught: list[str]) -> None:
    """The walk-forward backtest; write its files, a summary and the equity curve."""
    from regimekit.project import FinanceProject
    from regimekit.ui.charts import equity_chart

    config = _load_config(job)
    project = FinanceProject(config, config_dir=request["config_dir"], out_dir=job / "out")
    _say("Running the walk-forward backtest (one fit per fold)")
    result = project.backtest(write=True)
    strategy = result.extras.get("strategy")
    charts = [] if strategy is None or len(strategy) == 0 else [equity_chart(job, strategy)]
    _write_json(
        job / "results.json",
        {
            "metrics": _records(result.metrics),
            "summary": _records(result.summary.reset_index(drop=result.summary.index.name is None)),
            "folds": _records(result.folds),
            "report": (job / "out" / "report.md").read_text(encoding="utf-8"),
            "warnings": list(dict.fromkeys([*config.warnings, *caught])),
            "charts": charts,
        },
    )


# --- predict ------------------------------------------------------------------------------------------------


def _stats_differ(stored: Any, new: Any) -> bool:  # noqa: ANN401
    """Whether the preparation statistics differ from those the model was fitted with."""
    import numpy as np

    for name in ("cov_mean", "cov_std", "obs_mean", "obs_std"):
        a, b = getattr(stored, name), getattr(new, name)
        if (a is None) != (b is None):
            return True
        if a is not None and (np.shape(a) != np.shape(b) or not np.allclose(a, b, rtol=1e-8, atol=1e-12)):
            return True
    return False


def _data_dir(request: dict[str, Any], bundle: Path, name: str, config: Any) -> Path:  # noqa: ANN401
    """Where the model's local files are; a file uploaded for this run replaces the stored one."""
    from hsmmkit.utils.errors import DataError

    from regimekit.ui.store import csv_names, missing_csv
    from regimekit.ui.workspace import Workspace

    workspace = Workspace(Path(request["workspace"]))
    stored = workspace.model_data(name)
    if not csv_names(config):
        return bundle.parent
    uploads = dict(request.get("new_files") or {})
    needed = set(csv_names(config))
    if needed & set(uploads):
        merged = Path(request["job"]) / "data" / name
        merged.mkdir(parents=True, exist_ok=True)
        for stem in needed:
            source = Path(uploads[stem]) if stem in uploads else stored / f"{stem}.csv"
            if source.is_file():
                (merged / f"{stem}.csv").write_bytes(source.read_bytes())
        stored = merged
    missing = missing_csv(config, stored)
    if missing:
        raise DataError(
            f"the model reads local CSV files that are not available: {', '.join(missing)}", path="data.csv"
        )
    return stored


def _predict_one(job: Path, request: dict[str, Any], bundle: Path) -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    from hsmmkit.config.yaml_io import load_config

    from regimekit.config import FinanceConfig
    from regimekit.project import BUNDLE_SUFFIX, FinanceProject
    from regimekit.ui.charts import fan_charts, regime_forecast_chart
    from regimekit.ui.jobs import for_job
    from regimekit.ui.workspace import Workspace

    name = bundle.name.removesuffix(BUNDLE_SUFFIX)
    fit = FinanceProject.load(bundle)
    loaded = load_config(bundle / "config.resolved.yaml", FinanceConfig)
    assert isinstance(loaded, FinanceConfig)
    config = for_job(loaded, Workspace(Path(request["workspace"])))
    config.data.cache.snapshot = "latest"
    config.data.cache.max_age_days = 0  # "the latest available data"
    if request.get("end"):
        options = {**config.data.source.options(), "end": request["end"]}
        config.data.source = type(config.data.source).model_validate({"kind": "provider", **options})
    out = job / "out" / name
    project = FinanceProject(config, config_dir=_data_dir(request, bundle, name, config), out_dir=out)
    data = project.load_data()
    notes = []
    if _stats_differ(fit.prep_stats, data.prep_stats):
        notes.append(
            "the preparation statistics of the current data differ from those the model was fitted with "
            "(revised history or a different window): treat the covariate effects with care"
        )
    post = project.decode(fit, data, write=True)
    forecast = project.forecast(
        fit, data, horizon=request.get("horizon"), n_sim=request.get("n_sim"), write=True
    )

    symbols = list(config.data.primary.symbols)
    quantiles = np.asarray(forecast.cum_quantiles)
    probs = np.asarray(forecast.regime_probs)
    steps = range(1, quantiles.shape[0] + 1)
    dates = [str(t)[:10] for t in np.asarray(forecast.horizon_times)]
    quantile_table = pd.DataFrame(
        [
            {
                "step": step,
                "date": dates[step - 1],
                "series": symbol,
                **{
                    f"q{level:g}": quantiles[step - 1, q, s]
                    for q, level in enumerate(forecast.quantile_levels)
                },
            }
            for s, symbol in enumerate(symbols)
            for step in steps
        ]
    )
    prob_table = pd.DataFrame(
        {"step": list(steps), "date": dates, **{f"regime {k}": probs[:, k] for k in range(probs.shape[1])}}
    )
    quantile_table.to_csv(out / "quantiles.csv", index=False)
    prob_table.to_csv(out / "regime_probs.csv", index=False)
    filtered = np.asarray(post.filtered)[-1]
    current = int(np.argmax(filtered))
    pd.DataFrame({"regime": range(len(filtered)), "probability": filtered}).to_csv(
        out / "current_regime.csv", index=False
    )
    charts = [*fan_charts(out, forecast, symbols), regime_forecast_chart(out, forecast)]
    return {
        "ok": True,
        "data_date": str(forecast.origin_time)[:10],
        "symbols": symbols,
        "current_regime": current,
        "current_probability": float(filtered[current]),
        "current": [float(v) for v in filtered],
        "horizon": int(quantiles.shape[0]),
        "quantiles": _records(quantile_table),
        "regime_probs": _records(prob_table),
        "charts": charts,
        "warnings": notes,
    }


def run_predict(job: Path, request: dict[str, Any], caught: list[str]) -> None:
    """Predict with every requested model; a failing model does not stop the others."""
    from regimekit.project import BUNDLE_SUFFIX

    results: dict[str, Any] = {}
    for bundle in (Path(p) for p in request["models"]):
        name = bundle.name.removesuffix(BUNDLE_SUFFIX)
        _say(f"Predicting with {name}")
        before = len(caught)
        try:
            results[name] = _predict_one(job, {**request, "job": str(job)}, bundle)
            results[name]["warnings"] += list(dict.fromkeys(caught[before:]))
        except Exception as exc:
            traceback.print_exc()
            results[name] = {"ok": False, "error": _error(exc)}
        _write_json(job / "results.json", {"models": results})


# --- entry point -------------------------------------------------------------------------------------


def _error(exc: BaseException) -> dict[str, Any]:
    """`{type, message, path, field}` without API keys."""
    from regimekit.ui.form import field_of

    path = getattr(exc, "path", None)
    return {
        "type": type(exc).__name__,
        "message": scrub(str(exc)),
        "path": path,
        "field": field_of(path),
    }


_KINDS: dict[str, Callable[[Path, dict[str, Any], list[str]], None]] = {
    "fit": run_fit,
    "backtest": run_backtest,
    "predict": run_predict,
}


def main(argv: list[str] | None = None) -> int:
    """Run the job of the given folder; the outcome goes to `status.json`."""
    job = Path((sys.argv[1:] if argv is None else argv)[0])
    request = json.loads((job / "job.json").read_text(encoding="utf-8"))
    caught: list[str] = []

    def show(message: Any, category: type, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        del args, kwargs
        if issubclass(category, (UserWarning, RuntimeWarning)):
            caught.append(scrub(str(message)))
        _say(f"warning: {message}")

    with warnings.catch_warnings():
        warnings.simplefilter("default")
        warnings.showwarning = show
        try:
            from hsmmkit.utils.logging import configure_logging

            import regimekit  # noqa: F401  (x64 before any array)

            configure_logging("INFO")
            _KINDS[request["kind"]](job, request, caught)
        except Exception as exc:
            traceback.print_exc()
            _write_json(job / "status.json", {"state": "failed", "error": _error(exc)})
            return 1
    _write_json(job / "status.json", {"state": "done"})
    _say("Finished")
    return 0


if __name__ == "__main__":  # pragma: no cover  (covered in subprocesses)
    _watch_parent()
    sys.stdout = _Scrubbed(sys.stdout)
    sys.stderr = _Scrubbed(sys.stderr)
    sys.exit(main())
