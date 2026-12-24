"""PNG charts of the results, drawn in the worker process with `hsmmkit.plot` (extra `ui`)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from hsmmkit import plot


def _save(path: Path, draw: Callable[[Any], None], *, size: tuple[float, float] = (10.0, 3.4)) -> None:
    figure, axes = plt.subplots(figsize=size)
    try:
        draw(axes)
        figure.autofmt_xdate()
        figure.tight_layout()
        figure.savefig(path, dpi=110)
    finally:
        plt.close(figure)


def _legend(axes: Any) -> None:  # noqa: ANN401
    if axes.get_legend_handles_labels()[0]:
        axes.legend(loc="upper left", ncol=4, fontsize=8)


def aligned_prices(data: Any, obs: Any) -> np.ndarray:  # noqa: ANN401
    """The raw prices `(T, M)` at the times of the prepared dataset."""
    times = np.asarray(data.times).astype("datetime64[ns]")
    raw = np.asarray(obs.require_times()).astype("datetime64[ns]")
    index = np.clip(np.searchsorted(raw, times), 0, len(raw) - 1)
    return np.asarray(obs.values)[index]


def fit_charts(out: Path, fit: Any, data: Any, post: Any, obs: Any, symbols: list[str]) -> list[str]:  # noqa: ANN401
    """Price with regimes, returns with regimes, regime probabilities and duration distributions."""
    prices = SimpleNamespace(observations=aligned_prices(data, obs))
    # `hsmmkit` 0.5 adds a float to the last datetime64 when it shades regimes: give it numeric dates
    post = dataclasses.replace(post, times=mdates.date2num(np.asarray(post.times)))  # type: ignore[no-untyped-call]

    def price(axes: Any) -> None:  # noqa: ANN401
        plot.regimes.observations(post, prices, ax=axes)
        axes.xaxis_date()
        axes.set_ylabel(f"price {symbols[0]}")

    def returns(axes: Any) -> None:  # noqa: ANN401
        plot.regimes.observations(post, data, ax=axes)
        axes.xaxis_date()
        axes.set_ylabel("log-return")

    def probabilities(axes: Any) -> None:  # noqa: ANN401
        plot.regimes.probabilities(post, ax=axes)
        axes.xaxis_date()
        _legend(axes)

    def durations(axes: Any) -> None:  # noqa: ANN401
        nominal = float(data.nominal_dt)
        longest = fit.spec.duration.mean_sojourn(fit.params, nominal)
        d_max = int(min(max(float(np.max(np.asarray(longest))) / nominal * 4, 20), fit.spec.d_max))
        plot.durations.pmf(fit, ax=axes, nominal_dt=nominal, d_max=d_max)
        axes.set_xlabel("sojourn length (years)" if data.clock != "steps" else "sojourn length (steps)")
        _legend(axes)

    names = ["price.png", "returns.png", "probabilities.png", "durations.png"]
    for name, draw in zip(names, (price, returns, probabilities, durations), strict=True):
        _save(out / name, draw)
    return names


def fan_charts(out: Path, forecast: Any, symbols: list[str]) -> list[str]:  # noqa: ANN401
    """One fan chart of the cumulative log-return per series."""
    names = []
    for series, symbol in enumerate(symbols):

        def draw(axes: Any, series: int = series, symbol: str = symbol) -> None:  # noqa: ANN401
            plot.forecast.fan(forecast, series=series, ax=axes)
            axes.axhline(0.0, color="#888888", lw=0.7)
            axes.set_ylabel(f"cumulative log-return {symbol}")
            _legend(axes)

        _save(out / f"fan_{series}.png", draw)
        names.append(f"fan_{series}.png")
    return names


def regime_forecast_chart(out: Path, forecast: Any) -> str:  # noqa: ANN401
    """Regime probabilities over the forecast horizon."""
    probs = np.asarray(forecast.regime_probs)

    def draw(axes: Any) -> None:  # noqa: ANN401
        steps = np.arange(1, probs.shape[0] + 1)
        axes.stackplot(
            steps,
            probs.T,
            colors=[plot.PALETTE[k % len(plot.PALETTE)] for k in range(probs.shape[1])],
            labels=[f"regime {k}" for k in range(probs.shape[1])],
            alpha=0.9,
        )
        axes.set_ylim(0.0, 1.0)
        axes.set_xlabel("steps ahead")
        axes.set_ylabel("probability")
        _legend(axes)

    _save(out / "regime_forecast.png", draw)
    return "regime_forecast.png"


def equity_chart(out: Path, strategy: Any) -> str:  # noqa: ANN401
    """The equity curve of the backtest strategy (`strategy` is the hook's table)."""

    def draw(axes: Any) -> None:  # noqa: ANN401
        axes.plot(strategy["time"], strategy["equity"], color="#0072B2", lw=1.2)
        axes.set_ylabel("equity (out of sample)")

    _save(out / "equity.png", draw)
    return "equity.png"
