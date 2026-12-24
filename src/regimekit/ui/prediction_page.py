"""Prediction Mode: choose saved models, run inference on current data, show and save (ST-87)."""

from __future__ import annotations

import csv
import datetime as dt
import io
from typing import Any

import pandas as pd
import streamlit as st

from regimekit.ui import shell, store
from regimekit.ui.jobs import BusyError, Job


def _settings() -> None:
    st.caption("Nothing has to be entered: each model uses the data and settings it was saved with.")
    with st.expander("Optional settings"):
        a, b, c = st.columns(3)
        a.number_input(
            "Forecast horizon (steps)", min_value=1, step=1, value=None, placeholder="as saved",
            key="p_horizon",
        )  # fmt: skip
        b.number_input(
            "Simulated paths", min_value=1, step=100, value=None, placeholder="as saved", key="p_n_sim"
        )
        c.date_input(
            "Data up to", value=None, min_value=dt.date(1900, 1, 1), format="YYYY-MM-DD", key="p_end"
        )
        st.session_state["p_new"] = _new_files()


def _new_files() -> dict[str, str]:
    """Newer CSV files for models that read local data (`{file name: path}`)."""
    workspace = shell.runner().workspace
    folder = workspace.data / "predict_uploads"
    files = st.file_uploader(
        "Newer CSV files (only for models trained on CSV data)", type=["csv"],
        accept_multiple_files=True, key="p_files",
    )  # fmt: skip
    stored: dict[str, str] = {}
    for file in files or []:
        name = file.name.removesuffix(".csv")
        text = file.getvalue().decode("utf-8-sig", errors="replace")
        columns = [c.strip() for c in next(csv.reader(io.StringIO(text)), [])]
        try:
            store.store_csv(
                workspace,
                name,
                file.getvalue(),
                series="value" in columns,
                adjusted="adj_close" in columns,
                folder=folder,
            )
            stored[name] = str(folder / f"{name}.csv")
        except ValueError as exc:
            st.error(f"{file.name}: {exc}")
    return stored


def _selected(models: list[store.SavedModel]) -> list[store.SavedModel]:
    chosen = st.session_state.get("p_models", [])
    return [m for m in models if st.session_state.get("p_all") or m.name in chosen]


def _start() -> None:
    """Start the inference with the entries as they are now (not as they were when the page was drawn)."""
    horizon, n_sim, end = (st.session_state.get(k) for k in ("p_horizon", "p_n_sim", "p_end"))
    jobs = shell.runner()
    st.session_state.pop("p_saved", None)
    models = _selected(store.list_models(jobs.workspace))
    if not models:  # the selection was cleared just before the click
        return
    try:
        st.session_state["predict_job"] = jobs.start(
            "predict",
            {
                "models": [str(m.path) for m in models],
                "horizon": None if horizon is None else int(horizon),
                "n_sim": None if n_sim is None else int(n_sim),
                "end": None if end is None else end.isoformat(),
                "new_files": st.session_state.get("p_new", {}),
            },
        )
        st.session_state.pop("p_busy", None)
    except BusyError as exc:
        st.session_state["p_busy"] = str(exc)


def _selection() -> None:
    models = store.list_models(shell.runner().workspace)
    if not models:
        st.info("No saved models yet. Train a model and save it first.")
        return
    st.subheader("Saved models")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "name": m.name,
                    "tickers": ", ".join(m.symbols),
                    "regimes": m.n_states,
                    "families": m.families,
                    "data": m.provider,
                    "trained on": m.trained_on,
                    "problem": m.error,
                }
                for m in models
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    everything = st.checkbox("All models", key="p_all")
    st.multiselect("Models to use", [m.name for m in models], key="p_models", disabled=everything)
    st.button("Start inference", type="primary", disabled=not _selected(models), on_click=_start)
    if "p_busy" in st.session_state:
        st.warning(st.session_state["p_busy"])


def _comparison(results: dict[str, Any]) -> None:
    rows = []
    for name, result in results.items():
        if not result["ok"]:
            continue
        last = result["horizon"]
        for row in result["quantiles"]:
            if row["step"] == last:
                rows.append(
                    {
                        "model": name,
                        "data date": result["data_date"],
                        "current regime": result["current_regime"],
                        "probability": result["current_probability"],
                        **{k: v for k, v in row.items() if k != "date"},
                    }
                )
    if len(rows) > 1:
        st.subheader("Comparison at the end of the horizon (cumulative log-return)")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _one(job: Job, name: str, result: dict[str, Any]) -> None:
    st.subheader(name)
    if not result["ok"]:
        error = result["error"]
        st.error(shell.describe(error))
        return
    a, b, c = st.columns(3)
    a.metric("Current regime", f"regime {result['current_regime']}")
    b.metric("Probability", f"{result['current_probability']:.1%}")
    c.metric("Data date", result["data_date"])
    for warning in result["warnings"]:
        st.warning(warning)
    folder = job.path / "out" / name
    st.markdown("**Regime probabilities over the horizon**")
    st.image(str(folder / result["charts"][-1]))
    st.dataframe(pd.DataFrame(result["regime_probs"]), hide_index=True, width="stretch")
    st.markdown("**Forecast quantiles of the cumulative log-return**")
    for chart in result["charts"][:-1]:
        st.image(str(folder / chart))
    st.dataframe(pd.DataFrame(result["quantiles"]), hide_index=True, width="stretch")


def _save(job: Job, names: list[str]) -> None:
    try:
        st.session_state["p_saved"] = str(store.save_predictions(shell.runner().workspace, job.path, names))
    except OSError as exc:
        st.error(f"The predictions were not saved: {exc}")


def _results(job: Job) -> None:
    if job.state == "cancelled":
        st.warning("Cancelled.")
        return
    if not shell.show_job(job):
        return
    try:
        results = job.results()["models"]
    except (OSError, ValueError, KeyError):
        st.error("The results are no longer available; start the inference again.")
        return
    st.header("Predictions")
    _comparison(results)
    for name, result in results.items():
        _one(job, name, result)
    good = [name for name, result in results.items() if result["ok"]]
    if not good:
        return
    a, b = st.columns(2)
    a.button("Save predictions", on_click=_save, args=(job, good))
    b.download_button(
        "Download (zip)", store.zip_predictions(job.path, good), "predictions.zip", "application/zip"
    )
    if "p_saved" in st.session_state:
        st.success(f"Saved to {st.session_state['p_saved']}")


def render() -> None:
    """Draw Prediction Mode."""
    st.header("Prediction")
    _settings()
    if st.button("Get predictions", type="primary"):
        st.session_state["p_list"] = True
    if st.session_state.get("p_list"):
        _selection()
    job = st.session_state.get("predict_job")
    if job is not None:
        st.divider()
        _results(job)
