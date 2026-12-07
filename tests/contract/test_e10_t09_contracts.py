"""E10-T09 AC4: the finance components pass the `hsmmkit.testing` contract suites.

`trading` (clock), `gbm` (emission family) and `sharpe`, `max_drawdown`, `turnover`, `hit_rate` (metrics) are
registered into the family and metric suites here; the `provider` source is run through `check_source` in
`tests/finance/test_e10_t04b_provider_source.py`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from hsmmkit.plugins import REGISTRY
from hsmmkit.testing import family_contract, metric_contract
from hsmmkit.testing.clock_contract import check_clock
from hsmmkit.testing.family_contract import (  # noqa: F401  (pytest collects these)
    FamilyCase,
    pytest_generate_tests,
    test_family_contract,
)
from hsmmkit.testing.metric_contract import MetricCase
from scipy import stats

from regimekit.emission.gbm import GBMFamily

pytestmark = pytest.mark.finance


def _theta(key: jax.Array, n: int, m: int, k: int) -> dict[str, jax.Array]:
    k1, k2, k3, k4 = jax.random.split(key, 4)
    theta = {
        "emission.mu": 0.05 * jax.random.normal(k1, (n, m)),
        "emission.sigma": 0.1 + jax.random.uniform(k2, (n, m)) * 0.2,
    }
    if k:
        theta["emission.gamma"] = 0.5 * jax.random.normal(k3, (n, k))
        theta["emission.delta"] = 0.3 * jax.random.normal(k4, (n, k))
    return theta


def _data(key: jax.Array, t: int, m: int) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    k1, k2 = jax.random.split(key)
    return (
        0.1 * jax.random.normal(k1, (t, m)),
        jnp.full((t,), 1.0 / 252.0),
        jax.random.normal(k2, (t, 1)),
    )


def _gbm_ref(y: jax.Array, dt: jax.Array, theta: dict[str, jax.Array], z: jax.Array | None) -> np.ndarray:
    """Closed form of the GBM log-return density `N((mu - s^2/2) dt, s^2 dt)`, independent of the family."""
    del z
    mu, s, d = np.asarray(theta["emission.mu"]), np.asarray(theta["emission.sigma"]), np.asarray(dt)
    mean = (mu[None] - 0.5 * s[None] ** 2) * d[:, None, None]
    sd = s[None] * np.sqrt(d)[:, None, None]
    return stats.norm.logpdf(np.asarray(y)[:, None, :], mean, sd).sum(-1)


family_contract.register_case(
    FamilyCase(
        name="gbm",
        factory=GBMFamily,
        theta_factory=_theta,
        data_factory=_data,
        scipy_logpdf=_gbm_ref,
        covariate_factory=lambda: GBMFamily(mean_idx=(0,), scale_idx=(0,)),
        clocks=("steps", "calendar", "trading"),
    )
)


def _strategy_ctx() -> dict[str, object]:
    """A strategy trace with positions, returns, gross returns and turnover on a daily grid."""
    rng = np.random.default_rng(3)
    n = 60
    position = rng.choice([0.0, 1.0], size=n)
    gross = position * rng.normal(0.0005, 0.01, size=n)
    turnover = np.abs(np.diff(position, prepend=0.0))
    trace = pd.DataFrame(
        {
            "position": position,
            "gross": gross,
            "turnover": turnover,
            "return": gross - 0.0001 * turnover,
            "dt": np.full(n, 1.0 / 252.0),
        }
    )
    return {
        "strategy": trace,
        "extras": {"strategy": trace},
    }  # `needs` names `strategy`; the metrics read extras


for _name in ("sharpe", "max_drawdown", "turnover", "hit_rate"):
    metric_contract.register_case(
        MetricCase(name=_name, metric=REGISTRY.get("metric", _name), ctx_factory=_strategy_ctx)
    )


def test_e10_t09_trading_clock_passes_the_clock_contract() -> None:
    """The registered `trading` clock passes `check_clock`."""
    check_clock("trading")


def test_e10_t09_finance_components_carry_the_regimekit_provenance() -> None:
    """Every component registered by `regimekit` reports the provenance `regimekit`."""
    for kind, name in [
        ("clock", "trading"),
        ("transform", "log_returns"),
        ("source", "provider"),
        ("emission", "gbm"),
        ("init", "rollvol_kmeans"),
        ("metric", "sharpe"),
        ("metric", "max_drawdown"),
        ("metric", "turnover"),
        ("metric", "hit_rate"),
    ]:
        entry = next(e for e in REGISTRY.entries(kind) if e.name == name)  # type: ignore[arg-type]
        assert entry.provenance == "regimekit", (kind, name, entry.provenance)


@pytest.mark.parametrize("name", sorted(metric_contract.CASES))
def test_e10_t09_metric_contract(name: str) -> None:
    """The finance metrics run every metric-contract check."""
    metric_contract.check_metric(metric_contract.CASES[name])
