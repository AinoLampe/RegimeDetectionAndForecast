"""Synthetic data of the finance presets: `fixture(seed) -> {relative path: DataFrame}` (deterministic)."""

from __future__ import annotations

import numpy as np
import pandas as pd

DT = 1.0 / 252.0  # the trading clock's nominal step; only used to simulate (the model reads its own clock)


def _regimes(rng: np.random.Generator, n_days: int, mean_sojourn: np.ndarray) -> np.ndarray:
    """Regime path with geometric sojourns; a jump goes to another regime."""
    n = mean_sojourn.shape[0]
    path = np.empty(n_days, dtype=np.int64)
    state, t = int(rng.integers(n)), 0
    while t < n_days:
        length = int(rng.geometric(1.0 / mean_sojourn[state]))
        path[t : t + length] = state
        t += length
        state = int(rng.choice([s for s in range(n) if s != state]))
    return path


def _prices(
    rng: np.random.Generator, regimes: np.ndarray, mu: np.ndarray, sigma: np.ndarray, start_level: float
) -> np.ndarray:
    """GBM index levels along the regime path."""
    s, m = sigma[regimes], mu[regimes]
    log_ret = (m - 0.5 * s**2) * DT + s * np.sqrt(DT) * rng.standard_normal(regimes.shape[0])
    return start_level * np.exp(np.cumsum(log_ret))


def dax_3state_fixture(seed: int = 0) -> dict[str, pd.DataFrame]:
    """Three years of an index (volatilities 12/18/35 %), a VIX-like level and a spread-like series."""
    rng = np.random.default_rng(seed)
    n_days = 3 * 252
    dates = pd.bdate_range("2021-01-04", periods=n_days).strftime("%Y-%m-%d")
    sigma = np.array([0.12, 0.18, 0.35])
    regimes = _regimes(rng, n_days, np.array([60.0, 120.0, 30.0]))
    close = _prices(rng, regimes, np.array([-0.30, 0.0, 0.20]), sigma, 3000.0)
    level = np.empty(n_days)
    level[0] = 15.0
    for t in range(1, n_days):  # mean-reverting VIX-like level whose target rises with volatility
        level[t] = (
            level[t - 1] + 0.1 * (10.0 + 60.0 * sigma[regimes[t]] - level[t - 1]) + rng.normal(0.0, 0.6)
        )
    spread = np.sin(np.arange(n_days) / 40.0) + rng.normal(0.0, 0.1, n_days)
    return {
        "data/SYNTH_INDEX.csv": pd.DataFrame({"time": dates, "close": close}),
        "data/SYNTH_VIX.csv": pd.DataFrame({"time": dates, "value": np.maximum(level, 5.0)}),
        "data/SYNTH_SPREAD.csv": pd.DataFrame({"time": dates, "value": spread}),
    }


def two_regime_fixture(seed: int = 0) -> dict[str, pd.DataFrame]:
    """Four years of an index with a calm and a turbulent regime."""
    rng = np.random.default_rng(seed)
    n_days = 4 * 252
    dates = pd.bdate_range("2020-01-06", periods=n_days).strftime("%Y-%m-%d")
    regimes = _regimes(rng, n_days, np.array([100.0, 40.0]))
    close = _prices(rng, regimes, np.array([0.08, -0.15]), np.array([0.12, 0.35]), 100.0)
    return {"data/two_regime.csv": pd.DataFrame({"time": dates, "close": close, "regime": regimes})}
