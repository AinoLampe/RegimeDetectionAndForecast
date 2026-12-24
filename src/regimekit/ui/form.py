"""The form behind Training Mode: fields, defaults, validation and YAML round trip (ST-83).

A form is a plain `dict` of field values. `build_config` turns it into a validated `FinanceConfig`;
`form_from_config` does the reverse. A form loaded from YAML keeps the whole configuration as its `base`,
so settings without a field survive. Text fields that are left empty keep the base value (or the default).
"""

from __future__ import annotations

import copy
import datetime as dt
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any

from hsmmkit.config.migrate import migrate
from hsmmkit.config.schema import parse_project_config
from hsmmkit.data.contracts import LAG_PREFIX
from hsmmkit.model.build import BuildInputs, build_model_spec_from
from hsmmkit.utils.clock import get_clock
from hsmmkit.utils.errors import ConfigError, HsmmkitError
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from regimekit.config import FinanceConfig

EMISSION_FAMILIES = ("gbm", "student_t", "ou", "merton")
DURATION_FAMILIES = ("negbin", "geometric", "lognormal", "gamma")
EXPLICIT_DURATIONS = ("lognormal", "gamma")
PRICE_PROVIDERS = ("yfinance", "stooq", "tiingo", "csv")
SERIES_PROVIDERS = ("fred", "cboe", "yfinance", "stooq", "tiingo", "csv")
INTERVALS = ("1d", "1wk", "1mo", "1h")
TRANSFORMS = ("log", "diff", "pct", "zscore")
INIT_STRATEGIES = ("rolling_kmeans", "lattice_jitter", "random")
USES = ("transition", "duration")
DEFAULT_CACHE = "~/.cache/regimekit"
API_KEYS = ("FRED_API_KEY", "STOOQ_API_KEY", "TIINGO_API_KEY")

#: Emission parameters per family: config key -> (field, label).
EMISSION_PARAMS: dict[str, dict[str, tuple[str, str]]] = {
    "gbm": {"mu": ("gbm_mu", "Drift mu (per year)"), "sigma": ("gbm_sigma", "Volatility sigma (per year)")},
    "student_t": {
        "m": ("t_m", "Location m"),
        "s": ("t_s", "Scale s"),
        "nu": ("t_nu", "Degrees of freedom nu"),
    },
    "ou": {
        "m": ("ou_m", "Long-run mean m"),
        "kappa": ("ou_kappa", "Mean-reversion speed kappa"),
        "sigma": ("ou_sigma", "Volatility sigma"),
    },
    "merton": {
        "mu": ("mj_mu", "Drift mu (per year)"),
        "sigma": ("mj_sigma", "Diffusion volatility sigma"),
        "lam": ("mj_lam", "Jumps per year lambda"),
        "m_j": ("mj_m", "Mean jump size m_J"),
        "s_j": ("mj_s", "Jump size spread s_J"),
    },
}
_ORDERED = {"gbm": "sigma", "student_t": "s", "ou": "sigma", "merton": "sigma"}  # sorted across regimes
_PRIMARY = {"negbin": "rate", "geometric": "rate", "gamma": "scale", "lognormal": "mu_log"}
_SECONDARY = {"gamma": "shape", "lognormal": "sd_log"}

#: Fields a user has to fill in: field -> label.
REQUIRED = {
    "n_states": "Number of regimes",
    "emission": "Return distribution",
    "duration": "Duration distribution",
    "symbols": "Ticker symbols",
    "start": "Start date",
}

_DEFAULTS: dict[str, Any] = {
    "n_states": None,
    "emission": None,
    "duration": None,
    "gbm_mu": "",
    "gbm_mu_mode": "fixed",
    "gbm_sigma": "",
    "t_m": "",
    "t_s": "",
    "t_nu": "",
    "ou_m": "",
    "ou_kappa": "",
    "ou_sigma": "",
    "mj_mu": "",
    "mj_sigma": "",
    "mj_lam": "",
    "mj_m": "",
    "mj_s": "",
    "sojourn": "",
    "r": "",
    "provider": "yfinance",
    "symbols": "",
    "interval": "1d",
    "start": "",
    "end": "",
    "adjusted": True,
    "column": "close",
    "covariates": [],
    "horizon": 20,
    "backtest_horizons": "1, 5, 20",
    "engine": "auto",
    "d_max": None,
    "order": 1,
    "initial_state": "uniform",
    "optimizer": "lbfgs",
    "max_iter": 1000,
    "tol_f": "1e-09",
    "tol_g": "1e-06",
    "restarts": 8,
    "seed": 42,
    "init": list(INIT_STRATEGIES),
    "use_priors": True,
    "std_errors": True,
    "emission_prior_sd": "1.0",
    "duration_prior_sd": "1.0",
    "dirichlet_alpha": "1.0",
    "coef_prior_sd": "1.0",
    "n_sim": 10000,
    "quantiles": "0.05, 0.25, 0.5, 0.75, 0.95",
    "forecaster": "bootstrap",
    "block_length": 10,
    "scheme": "expanding",
    "initial_train": "8",
    "rolling_window": "",
    "refit_every": 63,
    "embargo": 0,
    "strategy": "regime_long_flat",
    "flat_regime": 0,
    "prob_above": "0.6",
    "flat_use": "filtered",
    "cost_bps": "5",
    "target_vol": "0.15",
}

#: Labels of the fields an error can point to.
FIELD_LABELS = {
    **REQUIRED,
    "provider": "Price source",
    "interval": "Interval",
    "end": "End date",
    "covariates": "Covariates",
    "sojourn": "Expected regime length",
    "r": "Negative-binomial shape r",
    "d_max": "Longest regime",
    "engine": "Engine",
    "order": "Transition order",
    "init": "Starting strategies",
    "restarts": "Restarts",
    "max_iter": "Maximum iterations",
    "quantiles": "Quantiles",
    "horizon": "Forecast horizon",
    "n_sim": "Simulated paths",
    "initial_train": "First training window",
    "rolling_window": "Rolling window",
    "backtest_horizons": "Backtest horizons",
    "strategy": "Trading rule",
    "flat_regime": "Be flat in regime",
    "prob_above": "Probability threshold",
    **{name: label for params in EMISSION_PARAMS.values() for name, label in params.values()},
}

_BASE_CONFIG: dict[str, Any] = {
    "schema_version": 2,
    "project": {"name": "ui_model", "seed": 42, "output_dir": "runs/ui_model", "log_level": "INFO"},
    "data": {
        "source": {"kind": "provider", "field": "close"},
        "clock": "trading",
        "clock_options": {"bars_per_day": 1},
        "cache": {"snapshot": "latest", "max_age_days": 1},
        "covariates": [],
        "preparation": {
            "observation_transform": "log_returns",
            "standardize_covariates": True,
            "missing_observations": "drop",
        },
    },
    "model": {
        "engine": "expanded",
        "initial_state": "uniform",
        "emission": {"family": None, "params": {}},
        "duration": {"family": None, "params": {}, "covariates": []},
        "transition": {
            "mode": "jump",
            "order": 1,
            "duration_conditioning": "current",
            "covariates": [],
            "prior": {"type": "dirichlet", "alpha": 1.0},
        },
    },
    "estimation": {"device": "auto"},
    "forecast": {},
    "evaluation": {
        "metrics": [
            "log_score",
            "crps",
            "pit_coverage",
            "bic",
            "icl",
            "regime_occupancy",
            "regime_persistence",
            "sharpe",
            "max_drawdown",
        ],
        "backtest": {},
    },
    "output": {"write": ["posterior", "forecast", "backtest", "strategy", "report"]},
}


@dataclass(frozen=True)
class FieldError:
    """A problem with one form field (`field` is `""` when no field can be named)."""

    field: str
    message: str


class FormError(ValueError):
    """The form does not give a valid configuration."""

    def __init__(self, errors: Sequence[FieldError]) -> None:
        """Keep the field errors."""
        self.errors = list(errors)
        super().__init__("; ".join(f"{e.field or 'form'}: {e.message}" for e in self.errors))


@dataclass
class Form:
    """Field values plus the configuration they were loaded from (`None` for a new model)."""

    values: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(_DEFAULTS))
    base: dict[str, Any] | None = None

    def set_n_states(self, n: int | None) -> None:
        """Change the number of regimes; per-regime fields that still hold their default follow."""
        old = self.values["n_states"]
        self.values["n_states"] = n
        if n is None or n < 2:
            return
        before = per_state_defaults(old) if old and old >= 2 else {}
        for name, text in per_state_defaults(n).items():
            current = self.values[name]
            if current == "" or current == before.get(name):
                self.values[name] = text


def per_state_defaults(n: int) -> dict[str, str]:
    """Pre-filled per-regime values for `n` regimes (the shipped examples for 3 regimes)."""

    def spread(low: float, high: float) -> list[float]:
        return [round(low * (high / low) ** (i / (n - 1)), 4) for i in range(n)]

    def ramp(low: float, high: float) -> list[float]:
        return [round(low + (high - low) * i / (n - 1), 4) for i in range(n)]

    sigma = {2: [0.12, 0.3], 3: [0.12, 0.18, 0.35]}.get(n) or spread(0.1, 0.4)
    mu = {2: [0.05, -0.1], 3: [-0.3, 0.0, 0.2]}.get(n) or ramp(-0.3, 0.2)
    sojourn = {2: [100, 40], 3: [60, 120, 30]}.get(n) or [60] * n
    r = [3, 3, 2] if n == 3 else [3] * n
    daily = [round(s / 16, 4) for s in sigma]
    lists: dict[str, Sequence[float]] = {
        "gbm_mu": mu,
        "gbm_sigma": sigma,
        "t_m": [0.0] * n,
        "t_s": sigma,
        "t_nu": [8] * n,
        "ou_m": [0.0] * n,
        "ou_kappa": [50] * n,
        "ou_sigma": daily,
        "mj_mu": [0.05] * n,
        "mj_sigma": sigma,
        "mj_lam": [1.0] * n,
        "mj_m": [-0.02] * n,
        "mj_s": [0.05] * n,
        "sojourn": sojourn,
        "r": r,
    }
    return {name: format_list(values) for name, values in lists.items()}


def format_list(values: Sequence[Any] | float | None) -> str:
    """Comma-separated text of a number or a list of numbers (floats keep every digit)."""
    if values is None:
        return ""
    if not isinstance(values, (list, tuple)):
        values = [values]
    return ", ".join(str(v) if not isinstance(v, float) else repr(v) for v in values)


# --- parsing --------------------------------------------------------------------------------------


class _Parser:
    """Reads typed values out of a form and collects one error per bad field."""

    def __init__(self, values: dict[str, Any]) -> None:
        self.values = values
        self.errors: list[FieldError] = []

    def fail(self, name: str, message: str) -> None:
        self.errors.append(FieldError(name, message))

    def text(self, name: str) -> str:
        return str(self.values.get(name) or "").strip()

    def number(self, name: str, kind: type = float, *, minimum: float | None = None) -> Any:  # noqa: ANN401
        raw = self.values.get(name)
        if raw is None or str(raw).strip() == "":
            return None
        try:
            value = kind(str(raw).strip())
        except ValueError:
            self.fail(name, f"{raw!r} is not a {'whole ' if kind is int else ''}number")
            return None
        if value != value or value in (float("inf"), float("-inf")):
            self.fail(name, "must be a finite number")
            return None
        if minimum is not None and value < minimum:
            self.fail(name, f"must be at least {minimum:g}")
            return None
        return value

    def numbers(
        self, name: str, *, length: int | None = None, kind: type = float, positive: bool = False
    ) -> list[Any] | None:
        raw = self.text(name)
        if not raw:
            return None
        try:
            values = [kind(part) for part in raw.replace(";", ",").split(",") if part.strip()]
        except ValueError:
            kind_name = "whole numbers" if kind is int else "numbers"
            self.fail(name, f"expected {kind_name} separated by commas, got {raw!r}")
            return None
        if not values:
            self.fail(name, "expected at least one number")
        elif any(v != v or abs(v) == float("inf") for v in values):
            self.fail(name, "must be finite numbers")
        elif positive and any(v <= 0 for v in values):
            self.fail(name, "every value must be greater than 0")
        elif length is not None and len(values) != length:
            self.fail(name, f"expected {length} values (one per regime), got {len(values)}")
        else:
            return values
        return None

    def date(self, name: str) -> str | None:
        raw = self.text(name)
        if not raw:
            return None
        try:
            return dt.date.fromisoformat(raw).isoformat()
        except ValueError:
            self.fail(name, f"{raw!r} is not a date in the form YYYY-MM-DD")
            return None

    def symbols(self, name: str) -> list[str]:
        parts = [p.strip() for p in self.text(name).replace(";", ",").split(",") if p.strip()]
        for part in parts:
            if any(c.isspace() for c in part) or any(c in part for c in "/\\"):
                self.fail(name, f"{part!r} is not a ticker symbol (separate symbols with commas)")
        if len(set(parts)) != len(parts):
            self.fail(name, "each symbol may appear only once")
        return parts


# --- form -> configuration ------------------------------------------------------------------------


def _set(target: dict[str, Any], key: str, value: Any) -> None:  # noqa: ANN401
    """Set `target[key]` unless the field was left empty."""
    if value is not None:
        target[key] = value


def _emission(parser: _Parser, base: dict[str, Any], n: int, one_series: bool) -> dict[str, Any]:
    family = parser.values["emission"]
    old = base.get("emission") or {}
    if old.get("family") == family:
        section: dict[str, Any] = copy.deepcopy(old)
    else:
        section = {"family": family, "params": {}}
        if family == "student_t":
            section["scale_by_dt"] = True
        if family == "ou":
            section["ar"] = {"p": 1}
    params = section.setdefault("params", {})
    prior_sd = parser.number("emission_prior_sd", minimum=0.0)
    full = section.get("covariance") == "full"
    for key, (name, _) in EMISSION_PARAMS[family].items():
        positive = key in ("sigma", "s", "nu", "kappa", "lam", "s_j")
        if full and key == "sigma" and "chol" in params:
            continue
        values = parser.numbers(name, length=n, positive=positive)
        if key not in params:
            params[key] = {"mode": "free"}
            if key == _ORDERED[family] and one_series:
                params[key]["constraint"] = "increasing"
                if prior_sd and family in ("gbm", "student_t"):  # the other families take no priors
                    params[key]["prior"] = {"type": "lognormal", "sd": prior_sd}
        param = params[key]
        fixed = param.get("mode") == "fixed"
        if family == "gbm" and key == "mu":
            fixed = parser.values["gbm_mu_mode"] == "fixed"
            if fixed or param.get("mode") == "fixed":
                if values is None:  # keep the numbers when the mode changes
                    values = param.get("values") or param.get("init")
                param["mode"] = "fixed" if fixed else "free"
                param["values" if fixed else "init"] = values
                param.pop("init" if fixed else "values", None)
                continue
        if values is not None:
            previous = param.get("values" if fixed else "init")
            if previous != values[0] or len(set(values)) > 1:  # a scalar `init` in YAML stays a scalar
                param["values" if fixed else "init"] = values
        if key == _ORDERED[family] and param.get("prior") and prior_sd:
            param["prior"]["sd"] = prior_sd
    return section


def _duration(parser: _Parser, base: dict[str, Any], n: int, clock: str) -> dict[str, Any]:
    family = parser.values["duration"]
    old = base.get("duration") or {}
    if old.get("family") == family:
        section: dict[str, Any] = copy.deepcopy(old)
    else:
        section = {"family": family, "params": {}, "covariates": list(old.get("covariates") or [])}
    params = section.setdefault("params", {})
    primary = _PRIMARY[family]
    secondary = _SECONDARY.get(family)
    prior_sd = parser.number("duration_prior_sd", minimum=0.0)
    if primary not in params:
        params[primary] = {"mode": "free"}
        if family in ("negbin", "geometric") and prior_sd:
            params[primary]["prior"] = {"type": "lognormal", "sd": prior_sd}
    if secondary and secondary not in params:
        params[secondary] = {"mode": "free"}
    sojourn = parser.numbers("sojourn", length=n, positive=True)
    if sojourn is not None:
        key = "init_mean_sojourn_steps" if clock == "steps" else "init_mean_sojourn_days"
        if key == "init_mean_sojourn_days" and params[primary].get("init_mean_sojourn_steps") is not None:
            key = "init_mean_sojourn_steps"
        params[primary][key] = sojourn
    if params[primary].get("prior") and prior_sd:
        params[primary]["prior"]["sd"] = prior_sd
    if family == "negbin":
        r = parser.numbers("r", length=n, kind=int, positive=True)
        _set(section, "r", r)
        if section.get("r") is None:
            parser.fail("r", "the negative-binomial duration needs one shape value r per regime")
    return section


def _covariates(parser: _Parser, data: dict[str, Any], model: dict[str, Any]) -> None:
    """`data.covariates` and the covariate lists of the transition and duration models."""
    old = {c["name"]: c for c in data.get("covariates") or []}
    listed = {use: list(model[use].get("covariates") or []) for use in USES}
    result: list[dict[str, Any]] = []
    chosen: dict[str, list[str]] = {use: [] for use in USES}
    seen: set[str] = set()
    for i, row in enumerate(parser.values.get("covariates") or []):
        name, series = str(row.get("name", "")).strip(), str(row.get("series", "")).strip()
        label = f"covariate {i + 1}"
        if not name or not series:
            parser.fail("covariates", f"{label}: name and series are required")
            continue
        if row.get("provider") == "csv" and (series.startswith(".") or any(c in series for c in "/\\:")):
            parser.fail("covariates", f"{label}: {series!r} is not a file name")
        if name in seen:
            parser.fail("covariates", f"{label}: the name {name!r} is used twice")
        seen.add(name)
        previous = old.get(row.get("origin") or name, {})
        entry = copy.deepcopy(previous) if previous else {}
        source = dict(entry.get("source") or {})
        source.update(kind="provider", provider=row.get("provider"), series=series)
        use = [u for u in USES if u in (row.get("use") or [])]
        kept = [
            u for u in entry.get("use_in") or [] if u not in USES or u not in listed or name not in listed[u]
        ]
        use_in = list(entry.get("use_in") or [])
        if [u for u in use_in if u not in kept] != use:
            use_in = [*kept, *[u for u in use if u not in kept]]
        entry.update(
            name=name,
            source=source,
            transform=list(row.get("transform") or []),
            lag=row.get("lag"),
            missing=row.get("missing"),
            max_staleness=row.get("max_staleness"),
            use_in=use_in,
        )
        if not use_in:
            parser.fail("covariates", f"{label} ({name}): choose what it influences")
        result.append(entry)
        for u in use:
            chosen[u].append(name)
    data["covariates"] = result
    for u in USES:
        keep = [n for n in listed[u] if n in chosen[u]]
        model[u]["covariates"] = keep + [n for n in chosen[u] if n not in keep]


def _assemble(form: Form, cache_dir: Path | str | None) -> tuple[dict[str, Any], _Parser]:
    """The configuration mapping of `form` plus the parser holding the field errors."""
    parser = _Parser(form.values)
    values = form.values
    cfg = copy.deepcopy(form.base if form.base is not None else _BASE_CONFIG)
    cfg.pop("warnings", None)
    for name, label in REQUIRED.items():
        if values.get(name) in (None, ""):
            parser.fail(name, f"{label} is required")

    data, model = cfg["data"], cfg["model"]
    clock = data.get("clock", "trading")
    n = parser.number("n_states", int, minimum=2)

    source = data["source"]
    symbols = parser.symbols("symbols")
    start, end = parser.date("start"), parser.date("end")
    if start and end and end <= start:
        parser.fail("end", "the end date must be after the start date")
    if start and start > dt.date.today().isoformat():
        parser.fail("start", "the start date is in the future")
    source.update(provider=values["provider"], interval=values["interval"], adjusted=bool(values["adjusted"]))
    source["field"] = parser.text("column") or source.get("field", "close")
    if symbols:
        source["symbols"] = symbols
    # an imported file may write a date and time; the field only replaces it when the day changes
    if start and not str(source.get("start", "")).startswith(start):
        source["start"] = start
    if end is None and not parser.text("end"):
        source["end"] = None
    elif end and not str(source.get("end") or "").startswith(end):
        source["end"] = end
    if cache_dir is not None and form.base is None:
        data["cache"]["dir"] = str(cache_dir)

    _covariates(parser, data, model)

    if n is not None:
        model["n_states"] = n
        if values.get("emission") in EMISSION_FAMILIES:
            model["emission"] = _emission(parser, model, n, len(symbols) <= 1)
        if values.get("duration") in DURATION_FAMILIES:
            model["duration"] = _duration(parser, model, n, clock)
    elif values.get("duration"):
        model["duration"]["family"] = values["duration"]

    engine = values["engine"]
    if engine == "auto":
        engine = "explicit" if values.get("duration") in EXPLICIT_DURATIONS else "expanded"
    model["engine"] = engine
    _set(model, "d_max", parser.number("d_max", int, minimum=1))
    model["initial_state"] = values["initial_state"]
    model["transition"]["order"] = parser.number("order", int, minimum=1) or 1
    alpha = parser.number("dirichlet_alpha", minimum=0.0)
    if alpha is not None:
        prior = model["transition"].get("prior") or {"type": "dirichlet"}
        model["transition"]["prior"] = {**prior, "alpha": alpha}
    _set(model["transition"], "coef_prior_sd", parser.number("coef_prior_sd", minimum=0.0))

    cfg["project"]["seed"] = parser.number("seed", int, minimum=0) or 0
    estimation = cfg.setdefault("estimation", {})
    estimation["optimizer"] = values["optimizer"]
    _set(estimation, "max_iter", parser.number("max_iter", int, minimum=1))
    _set(estimation, "tol_f", parser.number("tol_f", minimum=0.0))
    _set(estimation, "tol_g", parser.number("tol_g", minimum=0.0))
    _set(estimation, "restarts", parser.number("restarts", int, minimum=1))
    estimation["init"] = list(values["init"])
    estimation["use_priors"] = bool(values["use_priors"])
    estimation["std_errors"] = bool(values["std_errors"])

    forecast = cfg["forecast"]
    _set(forecast, "horizon", parser.number("horizon", int, minimum=1))
    _set(forecast, "n_sim", parser.number("n_sim", int, minimum=1))
    _set(forecast, "quantiles", parser.numbers("quantiles"))
    forecaster = dict(forecast.get("covariate_forecaster") or {})
    if forecaster.get("type") != values["forecaster"]:
        forecaster = {"type": values["forecaster"]}
    if values["forecaster"] == "bootstrap":
        _set(forecaster, "mean_block_length", parser.number("block_length", int, minimum=1))
    forecast["covariate_forecaster"] = forecaster

    _evaluation(parser, cfg["evaluation"])
    return cfg, parser


def _evaluation(parser: _Parser, evaluation: dict[str, Any]) -> None:
    values = parser.values
    backtest = evaluation.setdefault("backtest", {})
    backtest["scheme"] = values["scheme"]
    initial = parser.number("initial_train", minimum=0.0)
    if initial is not None:
        backtest["initial_train"] = initial
        backtest["initial_train_steps"] = None
    backtest["rolling_window"] = parser.number("rolling_window", minimum=0.0)
    rolling = values["scheme"] == "rolling" and backtest["rolling_window"] is None
    if rolling and backtest.get("rolling_window_steps") is None:
        parser.fail("rolling_window", "a rolling backtest needs the window length in years")
    _set(backtest, "refit_every_steps", parser.number("refit_every", int, minimum=1))
    _set(backtest, "embargo_steps", parser.number("embargo", int, minimum=0))
    _set(backtest, "horizons", parser.numbers("backtest_horizons", kind=int, positive=True))

    kind = values["strategy"]
    if kind == "none":
        evaluation["strategy"] = None
        evaluation["metrics"] = [
            m for m in evaluation["metrics"] if m not in ("sharpe", "max_drawdown", "turnover", "hit_rate")
        ]
        return
    old = evaluation.get("strategy") or {}
    strategy = copy.deepcopy(old) if old.get("type") == kind else {"type": kind}
    _set(strategy, "cost_bps", parser.number("cost_bps", minimum=0.0))
    if kind == "regime_long_flat":
        flat = dict(strategy.get("flat_if") or {})
        regime = parser.number("flat_regime", int, minimum=0)
        n = values["n_states"]
        if regime is not None and n and regime >= n:
            parser.fail("flat_regime", f"regimes are numbered 0 to {n - 1}")
        flat["regime"] = regime
        above = parser.number("prob_above", minimum=0.0)
        if above is not None and above > 1:
            parser.fail("prob_above", "a probability lies between 0 and 1")
        _set(flat, "prob_above", above)
        flat["use"] = values["flat_use"]
        strategy["flat_if"] = flat
    else:
        _set(strategy, "target_vol", parser.number("target_vol", minimum=0.0))
    evaluation["strategy"] = strategy


_PATHS: tuple[tuple[str, str], ...] = (
    ("data.source.symbols", "symbols"),
    ("data.source.start", "start"),
    ("data.source.end", "end"),
    ("data.source.provider", "provider"),
    ("data.source.interval", "interval"),
    ("data.covariates", "covariates"),
    ("data.primary.start", "start"),
    ("data.primary.end", "end"),
    ("data.primary.interval", "interval"),
    ("data.primary.provider", "provider"),
    ("data.provider", "provider"),
    ("data.symbols", "symbols"),  # the provider adapters name their arguments like this
    ("data.start", "start"),
    ("data.end", "end"),
    ("data.interval", "interval"),
    ("data.primary", "symbols"),
    ("data.csv", "symbols"),
    ("model.n_states", "n_states"),
    ("model.emission.family", "emission"),
    ("model.emission", "emission"),
    ("model.duration.r", "r"),
    ("model.duration.params", "sojourn"),
    ("model.duration", "duration"),
    ("model.d_max", "d_max"),
    ("model.engine", "engine"),
    ("model.transition.order", "order"),
    ("model.transition.covariates", "covariates"),
    ("estimation.init", "init"),
    ("estimation.restarts", "restarts"),
    ("estimation.max_iter", "max_iter"),
    ("forecast.quantiles", "quantiles"),
    ("quantiles", "quantiles"),
    ("forecast.horizon", "horizon"),
    ("forecast.n_sim", "n_sim"),
    ("evaluation.backtest.initial_train", "initial_train"),
    ("evaluation.backtest.rolling_window", "rolling_window"),
    ("evaluation.backtest.horizons", "backtest_horizons"),
    ("evaluation.strategy", "strategy"),
)


def field_of(path: str | None, values: dict[str, Any] | None = None) -> str:
    """The form field a configuration path belongs to (`""` when there is none)."""
    if not path:
        return ""
    family = (values or {}).get("emission")
    parts = path.split(".")
    if path.startswith("model.emission.params.") and family in EMISSION_PARAMS and len(parts) > 3:  # noqa: SIM102
        if parts[3] in EMISSION_PARAMS[family]:
            return EMISSION_PARAMS[family][parts[3]][0]
    for prefix, name in _PATHS:
        if path == prefix or path.startswith((f"{prefix}.", f"{prefix}[")):
            return name
    return ""


def _check_build(config: FinanceConfig) -> None:
    """Assemble the model without data: the rules of the families and engines the schema does not check."""
    by_use: dict[str, list[str]] = {
        "transition": list(config.model.transition.covariates),
        "duration": list(config.model.duration.covariates),
        "emission": [
            *config.model.emission.covariates.drift,
            *config.model.emission.covariates.log_vol,
        ],
    }
    n_series = len(config.data.primary.symbols)
    if config.model.emission.family == "ou":
        by_use["emission"] = [f"{LAG_PREFIX}1_y{i}" for i in range(n_series)]
    clock = get_clock(config.data.clock)
    nominal_dt = 1.0
    if clock.unit != "step":
        nominal_dt = 1.0 / (float(clock.days_per_year or 1.0) * config.data.bars_per_day)
    inputs = BuildInputs(
        n_series, {k: tuple(dict.fromkeys(v)) for k, v in by_use.items()}, config.data.clock, nominal_dt
    )
    build_model_spec_from(config, inputs)


def build_config(form: Form, *, cache_dir: Path | str | None = None) -> FinanceConfig:
    """The validated configuration of `form`.

    Args:
        form: the form.
        cache_dir: provider cache of a new model (an imported configuration keeps its own).

    Raises:
        FormError: one entry per problem, each naming the form field.
    """
    cfg, parser = _assemble(form, cache_dir)
    if parser.errors:
        raise FormError(parser.errors)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            config = parse_project_config(cfg, FinanceConfig)
            assert isinstance(config, FinanceConfig)
            _check_build(config)
    except ConfigError as exc:
        raise FormError([FieldError(field_of(exc.path, form.values), str(exc))]) from exc
    except (HsmmkitError, ValueError, NotImplementedError) as exc:
        raise FormError([FieldError("", str(exc))]) from exc
    return config


# --- configuration -> form ------------------------------------------------------------------------


def form_from_config(config: FinanceConfig) -> Form:
    """The form showing `config`; everything else stays in `Form.base`."""
    base = config.model_dump(mode="json")
    base.pop("warnings", None)
    form = Form(base=base)
    v = form.values
    model, data = base["model"], base["data"]
    source = data["source"]
    v.update(
        n_states=model["n_states"],
        emission=model["emission"]["family"],
        duration=model["duration"]["family"],
        provider=source["provider"],
        symbols=", ".join(source["symbols"]),
        interval=source["interval"],
        start=str(source["start"])[:10],
        end=str(source.get("end") or "")[:10],
        adjusted=source.get("adjusted", True),
        column=source.get("field", "close"),
    )
    unsupported = [
        f"{what} family {name!r}"
        for what, name, known in (
            ("emission", v["emission"], EMISSION_FAMILIES),
            ("duration", v["duration"], DURATION_FAMILIES),
        )
        if name not in known
    ]
    if unsupported:
        raise FormError([FieldError("", f"the app has no form for the {' and the '.join(unsupported)}")])

    params = model["emission"]["params"]
    for key, (name, _) in EMISSION_PARAMS[v["emission"]].items():
        param = params.get(key) or {}
        given = param.get("values") if param.get("mode") == "fixed" else param.get("init")
        if given is not None and not isinstance(given, list):
            given = [given] * model["n_states"]  # a scalar applies to every regime
        v[name] = format_list(given)
    if v["emission"] == "gbm":
        v["gbm_mu_mode"] = "fixed" if (params.get("mu") or {}).get("mode") == "fixed" else "free"
    ordered = params.get(_ORDERED[v["emission"]]) or {}
    v["emission_prior_sd"] = format_list((ordered.get("prior") or {}).get("sd"))
    primary = model["duration"]["params"].get(_PRIMARY[v["duration"]]) or {}
    v["sojourn"] = format_list(
        primary.get("init_mean_sojourn_days") or primary.get("init_mean_sojourn_steps")
    )
    v["duration_prior_sd"] = format_list((primary.get("prior") or {}).get("sd"))
    v["r"] = format_list(model["duration"].get("r"))

    listed = {use: model[use].get("covariates") or [] for use in USES}
    v["covariates"] = [
        {
            "origin": c["name"],
            "name": c["name"],
            "provider": (c.get("source") or {}).get("provider"),
            "series": (c.get("source") or {}).get("series"),
            "transform": list(c.get("transform") or []),
            "lag": c["lag"],
            "missing": c["missing"],
            "max_staleness": c["max_staleness"],
            "use": [u for u in USES if c["name"] in listed[u]],
        }
        for c in data["covariates"]
    ]

    estimation, forecast = base["estimation"], base["forecast"]
    transition = model["transition"]
    v.update(
        engine=model["engine"],
        d_max=model["d_max"],
        order=transition["order"],
        initial_state=model["initial_state"],
        optimizer=estimation["optimizer"],
        max_iter=estimation["max_iter"],
        tol_f=repr(estimation["tol_f"]),
        tol_g=repr(estimation["tol_g"]),
        restarts=estimation["restarts"],
        seed=base["project"]["seed"],
        init=list(estimation["init"]),
        use_priors=estimation["use_priors"],
        std_errors=estimation["std_errors"],
        dirichlet_alpha=format_list((transition.get("prior") or {}).get("alpha")),
        coef_prior_sd=format_list(transition.get("coef_prior_sd")),
        horizon=forecast["horizon"],
        n_sim=forecast["n_sim"],
        quantiles=format_list(forecast["quantiles"]),
        forecaster=forecast["covariate_forecaster"]["type"],
        block_length=forecast["covariate_forecaster"].get("mean_block_length") or 10,
    )
    backtest = base["evaluation"]["backtest"]
    v.update(
        scheme=backtest["scheme"],
        initial_train=format_list(backtest.get("initial_train")),
        rolling_window=format_list(backtest.get("rolling_window")),
        refit_every=backtest["refit_every_steps"],
        embargo=backtest["embargo_steps"],
        backtest_horizons=format_list(backtest["horizons"]),
    )
    strategy = base["evaluation"].get("strategy")
    v["strategy"] = "none" if strategy is None else strategy["type"]
    if strategy is not None:
        flat = strategy.get("flat_if") or {}
        v.update(
            cost_bps=format_list(strategy.get("cost_bps")),
            flat_regime=flat.get("regime", 0),
            prob_above=format_list(flat.get("prob_above", 0.6)),
            flat_use=flat.get("use", "filtered"),
            target_vol=format_list(strategy.get("target_vol")),
        )
    return form


def to_yaml(config: FinanceConfig) -> str:
    """The fully resolved configuration as YAML."""
    writer = YAML()
    writer.default_flow_style = False
    stream = StringIO()
    writer.dump(config.model_dump(mode="json", exclude={"warnings"}), stream)
    return stream.getvalue()


def from_yaml(text: str) -> Form:
    """The form of a YAML configuration (version-1 files are migrated).

    Raises:
        FormError: not YAML, not a valid finance configuration, or a family without a form.
    """
    try:
        raw = YAML(typ="safe").load(text)
        if not isinstance(raw, dict):
            raise FormError([FieldError("", "the file is not a configuration")])
        data = raw.get("data")
        source = data.get("source") if isinstance(data, dict) else None
        if isinstance(source, dict) and source.get("kind", "provider") != "provider":
            raise FormError([FieldError("", "the app supports data.source.kind 'provider' only")])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            config = parse_project_config(migrate(raw, FinanceConfig), FinanceConfig)
    except YAMLError as exc:
        raise FormError([FieldError("", f"cannot read the YAML file: {exc}")]) from exc
    except ConfigError as exc:
        raise FormError([FieldError(field_of(exc.path), str(exc))]) from exc
    except (TypeError, ValueError, AttributeError, KeyError, HsmmkitError) as exc:
        if isinstance(exc, FormError):
            raise
        raise FormError([FieldError("", f"the file is not a valid configuration: {exc}")]) from exc
    assert isinstance(config, FinanceConfig)
    if config.data.source.kind != "provider":
        raise FormError([FieldError("", "the app supports data.source.kind 'provider' only")])
    return form_from_config(config)
