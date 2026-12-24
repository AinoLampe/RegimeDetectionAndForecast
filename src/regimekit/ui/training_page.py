"""Training Mode: the two pages of the form and the "Train model" button (ST-85)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Sequence
from typing import Any

import streamlit as st

from regimekit.ui import form as forms
from regimekit.ui import results_view, shell, store
from regimekit.ui.jobs import BusyError, for_job
from regimekit.ui.workspace import Workspace

PAGES = ("1. Model and data", "2. Technical settings")
_PAGE_OF = {
    name: 1
    for name in (
        "engine", "d_max", "order", "initial_state", "optimizer", "max_iter", "tol_f", "tol_g", "restarts",
        "seed", "init", "use_priors", "std_errors", "emission_prior_sd", "duration_prior_sd",
        "dirichlet_alpha", "coef_prior_sd", "n_sim", "quantiles", "forecaster", "block_length", "scheme",
        "initial_train", "rolling_window", "refit_every", "embargo", "strategy", "flat_regime",
        "prob_above", "flat_use", "cost_bps", "target_vol",
    )
}  # fmt: skip
EXAMPLE_COVARIATES = (
    {
        "name": "log_vix",
        "provider": "fred",
        "series": "VIXCLS",
        "transform": ["log"],
        "use": list(forms.USES),
    },
    {"name": "term_spread", "provider": "fred", "series": "T10Y2Y", "transform": [], "use": ["transition"]},
)


def form() -> forms.Form:
    """The form of this browser session."""
    if "form" not in st.session_state:
        st.session_state["form"] = forms.Form()
    current: forms.Form = st.session_state["form"]
    return current


def _reset_widgets(names: Sequence[str] | None = None) -> None:
    """Forget widget values so that they are read from the form again."""
    for key in list(st.session_state):
        name = str(key)
        if name.startswith("w_") and (names is None or name[2:] in names):
            del st.session_state[key]


def load_yaml(text: str) -> None:
    """Replace the form by the configuration in `text`; problems are shown on the page."""
    try:
        st.session_state["form"] = forms.from_yaml(text)
    except forms.FormError as exc:
        st.session_state["yaml_errors"] = [e.message for e in exc.errors]
        return
    st.session_state.pop("yaml_errors", None)
    st.session_state["submitted"] = False
    _reset_widgets()


def _sync() -> None:
    """Copy the widget values into the form: callbacks and checks run before the widgets are drawn."""
    values = form().values
    for key in st.session_state:
        name = str(key)
        if name.startswith("w_") and name[2:] not in ("n_states", "covariates"):
            value = st.session_state[name]
            if isinstance(value, dt.date):
                value = value.isoformat()
            elif value is None and name[2:] in ("start", "end"):
                value = ""
            values[name[2:]] = value
        elif name.startswith("cov_") and not name.endswith("_remove"):
            _, index, field = name.split("_", 2)
            if int(index) < len(values["covariates"]):
                values["covariates"][int(index)][field] = st.session_state[name]


# --- widgets bound to the form --------------------------------------------------------------------------


def _errors_of(name: str) -> list[str]:
    return [e.message for e in st.session_state.get("errors", []) if e.field == name]


def _show_errors(name: str) -> None:
    for message in _errors_of(name):
        st.error(message)


def _label(name: str, label: str) -> str:
    return f"{label} *" if name in forms.REQUIRED else label


def _field(
    widget: Callable[..., Any],
    name: str,
    label: str,
    *args: Any,  # noqa: ANN401
    **kwargs: Any,  # noqa: ANN401
) -> None:
    """A widget whose value is `form().values[name]`."""
    key = f"w_{name}"
    values = form().values
    if key not in st.session_state:
        st.session_state[key] = values[name]
    widget(_label(name, label), *args, key=key, **kwargs)
    values[name] = st.session_state[key]
    _show_errors(name)


def _text(name: str, label: str, **kwargs: Any) -> None:  # noqa: ANN401
    value = form().values[name]
    if value is not None and not isinstance(value, str):  # e.g. `d_max` of an imported file
        form().values[name] = str(value)
    _field(st.text_input, name, label, **kwargs)


def _int(name: str, label: str, minimum: int, **kwargs: Any) -> None:  # noqa: ANN401
    _field(st.number_input, name, label, min_value=minimum, step=1, **kwargs)


def _choice(name: str, label: str, options: Sequence[Any], **kwargs: Any) -> None:  # noqa: ANN401
    options = list(options)
    value = form().values[name]
    if value is not None and value not in options:  # a value from an imported file
        options.append(value)
    _field(st.selectbox, name, label, options, **kwargs)


def _date(name: str, label: str, **kwargs: Any) -> None:  # noqa: ANN401
    key = f"w_{name}"
    values = form().values
    if key not in st.session_state:
        st.session_state[key] = dt.date.fromisoformat(values[name]) if values[name] else None
    st.date_input(
        _label(name, label),
        value=None,
        min_value=dt.date(1900, 1, 1),
        max_value=dt.date(2100, 12, 31),
        format="YYYY-MM-DD",
        key=key,
        **kwargs,
    )
    chosen = st.session_state[key]
    values[name] = "" if chosen is None else chosen.isoformat()
    _show_errors(name)


def _states_changed() -> None:
    form().set_n_states(st.session_state["w_n_states"])
    per_state = forms.per_state_defaults(3)
    _reset_widgets(list(per_state))


# --- page 1 -----------------------------------------------------------------------------------------


def _model_section() -> None:
    st.subheader("Model")
    values = form().values
    left, middle, right = st.columns(3)
    with left:
        options = list(range(2, 9))
        if values["n_states"] and values["n_states"] not in options:
            options.append(values["n_states"])
        _field(
            st.selectbox, "n_states", "Number of regimes", options, index=None,
            placeholder="choose", on_change=_states_changed,
        )  # fmt: skip
    with middle:
        _choice(
            "emission", "Return distribution", forms.EMISSION_FAMILIES, index=None, placeholder="choose",
            help="gbm: log-normal returns; student_t: heavy tails; ou: mean reversion; merton: jumps.",
        )  # fmt: skip
    with right:
        _choice(
            "duration", "Duration distribution", forms.DURATION_FAMILIES, index=None, placeholder="choose",
            help="How long a regime lasts. negbin and geometric use the fast engine.",
        )  # fmt: skip
    if not values["n_states"]:
        st.caption("Choose the number of regimes to see the per-regime starting values.")
        return
    st.caption("One value per regime, separated by commas. They are pre-filled with sensible defaults.")
    if values["emission"]:
        parameters = forms.EMISSION_PARAMS[values["emission"]]
        columns = st.columns(len(parameters))
        for column, (name, label) in zip(columns, parameters.values(), strict=True):
            with column:
                _text(name, label)
        if values["emission"] == "gbm":
            _choice(
                "gbm_mu_mode", "Drift", ("fixed", "free"),
                help="fixed: keep the drifts as given; free: estimate them.",
            )  # fmt: skip
    if values["duration"]:
        left, right = st.columns(2)
        with left:
            _text("sojourn", "Expected regime length (trading days)")
        if values["duration"] == "negbin":
            with right:
                _text("r", "Negative-binomial shape r")


def _upload_csv(label: str, key: str, *, series: bool) -> None:
    workspace = shell.runner().workspace
    files = st.file_uploader(label, type=["csv"], accept_multiple_files=True, key=key)
    for file in files or []:
        name = file.name.removesuffix(".csv")
        try:
            info = store.store_csv(
                workspace, name, file.getvalue(), series=series, adjusted=bool(form().values["adjusted"])
            )
            st.success(f"{info.name}: {info.rows} rows, {info.first} to {info.last}")
        except ValueError as exc:
            hint = ""
            if "adj_close" in str(exc):
                hint = " Untick *Adjusted prices* if the file has only the column `close`."
            st.error(f"{file.name}: {exc}.{hint}")


def _add_covariate(row: dict[str, Any]) -> None:
    _sync()
    defaults = {"name": "", "series": "", "transform": [], "lag": 1, "missing": "ffill", "max_staleness": 5}
    form().values["covariates"] = [*form().values["covariates"], {**defaults, **row}]
    _reset_covariate_widgets()


def _remove_covariate(index: int) -> None:
    _sync()
    rows = form().values["covariates"]
    form().values["covariates"] = [row for i, row in enumerate(rows) if i != index]
    _reset_covariate_widgets()


def _reset_covariate_widgets() -> None:
    for key in list(st.session_state):
        if str(key).startswith("cov_"):
            del st.session_state[key]


def _covariate_row(index: int, row: dict[str, Any]) -> None:
    def bind(widget: Callable[..., Any], field: str, label: str, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        key = f"cov_{index}_{field}"
        if key not in st.session_state:
            st.session_state[key] = row.get(field)
        widget(label, *args, key=key, **kwargs)
        row[field] = st.session_state[key]

    with st.container(border=True):
        a, b, c = st.columns(3)
        with a:
            bind(st.text_input, "name", "Name")
        with b:
            bind(st.selectbox, "provider", "Source", list(forms.SERIES_PROVIDERS))
        with c:
            bind(st.text_input, "series", "Series id (e.g. VIXCLS)")
        a, b, c = st.columns(3)
        with a:
            bind(st.multiselect, "transform", "Transformations", list(forms.TRANSFORMS))
        with b:
            bind(st.multiselect, "use", "Influences", list(forms.USES))
        with c:
            bind(st.number_input, "lag", "Lag (days)", min_value=1, step=1)
        a, b, c = st.columns(3)
        with a:
            bind(st.selectbox, "missing", "Missing values", ["ffill", "drop", "error"])
        with b:
            bind(st.number_input, "max_staleness", "Forward-fill at most (days)", min_value=0, step=1)
        with c:
            st.button("Remove", key=f"cov_{index}_remove", on_click=_remove_covariate, args=(index,))


def _data_section() -> None:
    st.subheader("Data")
    values = form().values
    a, b, c = st.columns(3)
    with a:
        _choice("provider", "Price source", forms.PRICE_PROVIDERS)
    with b:
        _text("symbols", "Ticker symbols", placeholder="^GDAXI, ^GSPC")
    with c:
        _choice("interval", "Interval", forms.INTERVALS)
    a, b, c = st.columns(3)
    with a:
        _date("start", "Start date")
    with b:
        _date("end", "End date (empty: today)")
    with c:
        _field(st.checkbox, "adjusted", "Adjusted prices")
        _text("column", "Price column")
    if values["provider"] == "csv":
        st.caption("Files are named after the symbol, with the columns time, close (and adj_close).")
        _upload_csv("Price CSV files", "upload_prices", series=False)

    st.markdown("**Covariates** (optional)")
    for index, row in enumerate(values["covariates"]):
        _covariate_row(index, row)
    a, b = st.columns(2)
    with a:
        st.button(
            "Add covariate", on_click=_add_covariate, args=({"provider": "fred", "use": ["transition"]},)
        )
    with b:
        if not values["covariates"]:
            st.button("Add VIX and term spread (FRED)", on_click=_add_examples)
    _show_errors("covariates")
    if any(row.get("provider") == "csv" for row in values["covariates"]):
        st.caption("Series files are named after the series id, with the columns time, value.")
        _upload_csv("Covariate CSV files", "upload_series", series=True)
    a, b = st.columns(2)
    with a:
        _int("horizon", "Forecast horizon (steps)", 1)
    with b:
        _text("backtest_horizons", "Backtest horizons")


def _add_examples() -> None:
    for row in EXAMPLE_COVARIATES:
        _add_covariate(dict(row))


# --- page 2 -----------------------------------------------------------------------------------------


def _technical_page() -> None:
    st.caption("Every setting here has a default.")
    st.subheader("Model")
    a, b, c, d = st.columns(4)
    with a:
        _choice("engine", "Engine", ("auto", "expanded", "explicit"))
    with b:
        _text("d_max", "Longest regime (steps)", placeholder="automatic")
    with c:
        _int("order", "Transition order", 1)
    with d:
        _choice("initial_state", "Initial regime", ("uniform", "stationary", "free"))
    st.subheader("Estimation")
    a, b, c = st.columns(3)
    with a:
        _choice("optimizer", "Optimizer", ("lbfgs", "adam"))
        _int("max_iter", "Maximum iterations", 1)
        _int("restarts", "Restarts", 1)
    with b:
        _text("tol_f", "Objective tolerance")
        _text("tol_g", "Gradient tolerance")
        _int("seed", "Random seed", 0)
    with c:
        _field(st.multiselect, "init", "Starting strategies", list(forms.INIT_STRATEGIES))
        _field(st.checkbox, "use_priors", "Use priors")
        _field(st.checkbox, "std_errors", "Standard errors")
    st.subheader("Priors")
    a, b, c, d = st.columns(4)
    with a:
        _text("emission_prior_sd", "Volatility prior sd")
    with b:
        _text("duration_prior_sd", "Duration prior sd")
    with c:
        _text("dirichlet_alpha", "Transition Dirichlet alpha")
    with d:
        _text("coef_prior_sd", "Covariate effect prior sd")
    st.subheader("Forecast")
    a, b, c, d = st.columns(4)
    with a:
        _int("n_sim", "Simulated paths", 1)
    with b:
        _text("quantiles", "Quantiles")
    with c:
        _choice("forecaster", "Future covariates", ("bootstrap", "random_walk", "ar1"))
    with d:
        _int("block_length", "Bootstrap block length", 1)
    st.subheader("Backtest")
    a, b, c, d, e = st.columns(5)
    with a:
        _choice("scheme", "Scheme", ("expanding", "rolling"))
    with b:
        _text("initial_train", "First training window (years)")
    with c:
        _text("rolling_window", "Rolling window (years)")
    with d:
        _int("refit_every", "Refit every (steps)", 1)
    with e:
        _int("embargo", "Embargo (steps)", 0)
    st.subheader("Trading rule used in the backtest")
    a, b, c = st.columns(3)
    with a:
        _choice("strategy", "Rule", ("regime_long_flat", "regime_target_vol", "none"))
        _text("cost_bps", "Trading cost (basis points)")
    if form().values["strategy"] == "regime_long_flat":
        with b:
            _int("flat_regime", "Be flat in regime", 0)
            _text("prob_above", "when its probability exceeds")
        with c:
            _choice("flat_use", "Probability", ("filtered",))
    elif form().values["strategy"] == "regime_target_vol":
        with b:
            _text("target_vol", "Target volatility (per year)")


# --- training ---------------------------------------------------------------------------------------


def validate(workspace: Workspace) -> tuple[Any, list[forms.FieldError]]:
    """`(configuration, [])` or `(None, problems)` of the current form."""
    try:
        config = forms.build_config(form(), cache_dir=workspace.cache)
    except forms.FormError as exc:
        return None, exc.errors
    missing = store.missing_csv(config, workspace.uploads)
    if missing:
        names = ", ".join(f"{n}.csv" for n in missing)
        where = "symbols" if set(missing) & set(config.data.primary.symbols) else "covariates"
        return None, [forms.FieldError(where, f"upload the file(s) {names}")]
    return config, []


def _train() -> None:
    """Start the fit when the form is valid (runs before the page is drawn, so errors show at once)."""
    jobs = shell.runner()
    _sync()
    st.session_state["submitted"] = True
    st.session_state.pop("busy", None)
    config, errors = validate(jobs.workspace)
    st.session_state["errors"] = errors
    if errors:
        return
    try:
        job = jobs.start(
            "fit", {"config_dir": str(jobs.workspace.uploads)}, config=for_job(config, jobs.workspace)
        )
    except BusyError as exc:
        st.session_state["busy"] = str(exc)
        return
    st.session_state["fit_job"] = job
    for key in ("backtest_job", "saved", "discarded", "confirm_overwrite"):
        st.session_state.pop(key, None)


def _train_button(key: str) -> None:
    errors = st.session_state.get("errors", [])
    st.button("Train model", type="primary", key=key, on_click=_train)
    if errors:
        lines = [f"- {PAGES[_PAGE_OF.get(e.field, 0)]}: {e.message}" for e in errors]
        st.error("Training was not started:\n\n" + "\n".join(lines))
    if "busy" in st.session_state:
        st.warning(st.session_state["busy"])


def _yaml_tools() -> None:
    with st.expander("Load or download the configuration (YAML)"):
        file = st.file_uploader("YAML configuration", type=["yaml", "yml"], key="yaml_file")
        if file is not None and st.button("Load this file"):
            load_yaml(file.getvalue().decode("utf-8", errors="replace"))
            st.rerun()
        for message in st.session_state.get("yaml_errors", []):
            st.error(message)
        config, _ = validate(shell.runner().workspace)
        if config is None:
            st.caption("Fill in the required fields to download the configuration.")
        else:
            st.download_button("Download YAML", forms.to_yaml(config), "regimekit.yaml", "text/yaml")


def render() -> None:
    """Draw Training Mode."""
    if "yaml_to_load" in st.session_state:
        load_yaml(st.session_state.pop("yaml_to_load"))
    _sync()
    if st.session_state.get("submitted"):  # keep the messages in step with the entries
        st.session_state["errors"] = validate(shell.runner().workspace)[1]
    st.header("Training")
    st.caption("Fields marked * are required.")
    first, second = st.tabs(list(PAGES))
    with first:
        _model_section()
        _data_section()
    with second:
        _technical_page()
    _yaml_tools()
    # one button per page, below it
    with first:
        _train_button("train_1")
    with second:
        _train_button("train_2")
    job = st.session_state.get("fit_job")
    if job is not None:
        st.divider()
        results_view.render(job)
