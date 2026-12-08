"""Two-index (`M = 2`) correlated `gbm` builders for E11-T09 tests (not collected)."""

from __future__ import annotations

import numpy as np
from hsmmkit.data.contracts import PreparedDataset
from hsmmkit.model.spec import ModelSpec

from regimekit import FinanceConfig
from tests.helpers.two_series import two_series_config

SIGMA = np.array([[0.10, 0.15], [0.35, 0.50]])  # (N, M)
MU = np.array([[0.08, 0.05], [-0.10, -0.05]])
RHO = (0.3, 0.8)  # correlation per regime
MEAN_SOJOURN_DAYS = (60.0, 30.0)


def true_covariances() -> np.ndarray:
    """`(N, 2, 2)` covariance per regime from `SIGMA` and `RHO`."""
    out = np.zeros((2, 2, 2))
    for i, rho in enumerate(RHO):
        s = SIGMA[i]
        out[i] = np.array([[s[0] ** 2, rho * s[0] * s[1]], [rho * s[0] * s[1], s[1] ** 2]])
    return out


def full_cov_config() -> FinanceConfig:
    """A 2-regime, 2-series `gbm` config with `covariance: full` (negbin durations, no covariates)."""
    cfg = two_series_config(symbols=("A", "B"))
    data = cfg.model_dump(mode="python")
    data["model"]["emission"] = {
        "family": "gbm",
        "covariance": "full",
        "params": {"mu": {"mode": "free", "init": [0.0, 0.0]}, "chol": {"mode": "free"}},
    }
    return FinanceConfig.model_validate(data)


def simulate_full(seed: int, t_len: int) -> tuple[ModelSpec, PreparedDataset]:
    """`(spec, data)`: a two-index dataset drawn from the true correlated model (shared regime path)."""
    import jax.numpy as jnp
    from hsmmkit.inference.simulate import simulate_dataset
    from hsmmkit.model.build import build_model_spec
    from hsmmkit.model.params import ParamManager
    from hsmmkit.statespace.builders import build_expanded
    from hsmmkit.utils.rng import key_for
    from jax import Array

    from tests.helpers.engine_fixtures import DT, make_dataset

    stub = make_dataset(np.zeros((t_len, 2)), np.full(t_len, DT))
    spec = build_model_spec(full_cov_config(), stub)
    manager = ParamManager(spec.param_specs)
    theta: dict[str, Array] = dict(manager.unflatten(manager.init_u()))
    chol = np.linalg.cholesky(true_covariances())
    theta["emission.mu"] = jnp.asarray(MU)
    theta["emission.chol"] = jnp.asarray(np.stack([chol[:, 0, 0], chol[:, 1, 0], chol[:, 1, 1]], axis=1))
    theta.update(spec.duration.init_from_mean_sojourn(jnp.asarray(MEAN_SOJOURN_DAYS), DT))
    data = simulate_dataset(
        key_for(seed, 1), theta, spec, build_expanded(spec), jnp.full((t_len,), DT), clock="trading"
    )
    return spec, data


def covariances_of(chol_packed: np.ndarray) -> np.ndarray:
    """`(N, 2, 2)` covariances from packed lower-triangular factors `(N, 3)` (row-major lower)."""
    out = np.zeros((chol_packed.shape[0], 2, 2))
    for i, (a, b, c) in enumerate(chol_packed):
        lower = np.array([[a, 0.0], [b, c]])
        out[i] = lower @ lower.T
    return out
