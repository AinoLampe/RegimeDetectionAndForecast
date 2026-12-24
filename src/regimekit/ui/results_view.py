"""Results of a finished fit: metrics, charts, the backtest on demand and saving the model (ST-86)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
from hsmmkit.config.yaml_io import load_config
from hsmmkit.utils.errors import HsmmkitError

from regimekit.config import FinanceConfig
from regimekit.ui import shell, store
from regimekit.ui.jobs import BusyError, Job


def _table(rows: list[dict[str, Any]]) -> None:
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.caption("Nothing to show.")


def _summary(job: Job, results: dict[str, Any]) -> None:
    st.header("Results")
    st.caption(f"{results['rows']} observations from {results['first']} to {results['last']} (in sample).")
    columns = st.columns(5)
    for column, (label, value) in zip(
        columns,
        (
            ("Log-likelihood", f"{results['loglik']:.2f}"),
            ("AIC", f"{results['aic']:.2f}"),
            ("BIC", f"{results['bic']:.2f}"),
            ("ICL", f"{results['icl']:.2f}"),
            ("Converged", f"{'yes' if results['converged'] else 'no'} ({results['n_iter']} it.)"),
        ),
        strict=True,
    ):
        column.metric(label, value)
    for warning in results["warnings"]:
        st.warning(warning)
    charts, regimes, parameters, restarts, quality = st.tabs(
        ["Charts", "Regimes", "Parameters", "Restarts", "Data quality"]
    )
    with charts:
        titles = (
            "Price and decoded regimes",
            "Returns and decoded regimes",
            "Regime probabilities",
            "Regime length distribution",
        )
        for title, name in zip(titles, results["charts"], strict=True):
            st.markdown(f"**{title}**")
            st.image(str(job.path / name))
    with regimes:
        _table(results["regimes"])
        st.markdown("**Transition probabilities** (at average covariate values)")
        _table(results["transition"])
    with parameters:
        _table(results["parameters"])
    with restarts:
        _table(results["restarts"])
    with quality:
        st.json(results["quality"] or {})


def _start_backtest(fit_job: Job) -> None:
    jobs = shell.runner()
    try:
        config = load_config(fit_job.path / "config.yaml", FinanceConfig)
        st.session_state["backtest_job"] = jobs.start(
            "backtest", {"config_dir": str(fit_job.path / "inputs")}, config=config
        )
        st.session_state.pop("busy", None)
    except (BusyError, HsmmkitError) as exc:
        st.session_state["busy"] = str(exc)


def _backtest(fit_job: Job) -> None:
    st.subheader("Walk-forward backtest")
    job = st.session_state.get("backtest_job")
    if job is None or job.state in ("failed", "cancelled"):
        st.caption("Out-of-sample scores and the trading rule. This refits the model several times.")
        st.button("Run backtest", on_click=_start_backtest, args=(fit_job,))
        if "busy" in st.session_state:
            st.warning(st.session_state["busy"])
    if job is None or not shell.show_job(job):
        return
    results = job.results()
    for warning in results["warnings"]:
        st.warning(warning)
    st.markdown("**Scores per horizon** (mean over folds; horizon 0: per training window)")
    _table(results["summary"])
    with st.expander("Per fold and horizon"):
        _table(results["metrics"])
        _table(results["folds"])
    for name in results["charts"]:
        st.markdown("**Equity curve of the trading rule**")
        st.image(str(job.path / name))
    with st.expander("Report"):
        st.markdown(results["report"])


def _save(fit_job: Job, name: str, overwrite: bool) -> None:
    jobs = shell.runner()
    backtest = st.session_state.get("backtest_job")
    try:
        path = store.save_model(
            jobs.workspace,
            fit_job.path,
            name.strip(),
            overwrite=overwrite,
            backtest_job=backtest.path if backtest is not None and backtest.state == "done" else None,
        )
    except store.ModelExistsError as exc:
        st.session_state["confirm_overwrite"] = name.strip()
        st.session_state["save_error"] = f"{exc}. Tick the box to overwrite it, then press Yes again."
        return
    except (ValueError, OSError, HsmmkitError) as exc:
        st.session_state["save_error"] = f"The model was not saved: {exc}"
        return
    st.session_state["saved"] = str(path)
    for key in ("save_error", "confirm_overwrite"):
        st.session_state.pop(key, None)


def _save_section(fit_job: Job) -> None:
    st.subheader("Save this model?")
    if "saved" in st.session_state:
        st.success(f"Saved to {st.session_state['saved']}")
        return
    if st.session_state.get("discarded"):
        st.info("The model was not saved.")
        return
    name = st.text_input("Model name", key="model_name", placeholder="e.g. dax three regimes")
    overwrite = False
    if st.session_state.get("confirm_overwrite") == name.strip():
        overwrite = st.checkbox("Overwrite the existing model", key="overwrite")
    yes, no = st.columns(2)
    if yes.button("Yes, save", type="primary"):
        _save(fit_job, name, overwrite)
        st.rerun()
    if no.button("No"):
        st.session_state["discarded"] = True
        st.rerun()
    if "save_error" in st.session_state:
        st.error(st.session_state["save_error"])


def render(job: Job) -> None:
    """Draw the progress of a fit job or, once it is done, its results."""
    if not shell.show_job(job):
        return
    try:
        results = job.results()
    except (OSError, ValueError):
        st.error("The results of this training are no longer available; train the model again.")
        return
    _summary(job, results)
    _backtest(job)
    _save_section(job)
