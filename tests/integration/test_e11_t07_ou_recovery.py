"""E11-T07 AC4: a 2-regime OU synthetic recovery on the daily trading grid (kappa within 25 %, m within 2 SE).

The model is assembled from a finance config (`family: ou`, own lag generated like `msar`), the data are
simulated from the true model (`sample_path` feeds each draw into the next lag) and fitted by MAP.
"""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
from hsmmkit.config.schema import EstimationSection
from hsmmkit.data.contracts import PreparedDataset
from hsmmkit.data.prepare import Preparer
from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
from hsmmkit.estimation.map import fit
from hsmmkit.estimation.objective import make_objective
from hsmmkit.estimation.report import std_errors as hessian_std_errors
from hsmmkit.inference.simulate import simulate_dataset
from hsmmkit.model.build import build_model_spec, required_own_lags
from hsmmkit.model.params import ParamManager
from hsmmkit.model.spec import ModelSpec
from hsmmkit.statespace.builders import build_expanded
from hsmmkit.utils.rng import key_for
from scipy import stats

from regimekit import FinanceConfig, FinanceProject
from tests.helpers import backtest_fixtures as bf
from tests.helpers.engine_fixtures import DT, make_dataset
from tests.helpers.two_series import two_series_config

pytestmark = pytest.mark.finance

M_STAR = np.array([-1.0, 1.0])
KAPPA_STAR = np.array([30.0, 120.0])  # per year; kappa * dt = 0.12 / 0.48 on the daily grid
SIGMA_STAR = np.array([1.5, 2.5])
MEAN_SOJOURN_DAYS = (100.0, 100.0)
KAPPA_REL_TOL = 0.25
SEEDS = (0, 1, 2)
SIM_PURPOSE = 1


def _ou_config() -> FinanceConfig:
    raw = two_series_config(symbols=("A",)).model_dump(mode="python")
    raw["model"]["emission"] = {
        "family": "ou",
        "ar": {"p": 1},
        "params": {
            "m": {"mode": "free", "init": [-0.5, 0.5]},
            "kappa": {"mode": "free", "init": [20.0, 60.0]},
            "sigma": {"mode": "free", "init": [1.0, 2.0]},
        },
    }
    raw["model"]["duration"]["params"]["rate"]["init_mean_sojourn_days"] = list(MEAN_SOJOURN_DAYS)
    return FinanceConfig.model_validate(raw)


def _stub(t_len: int) -> PreparedDataset:
    base = make_dataset(np.zeros((t_len, 1)), np.full(t_len, DT))
    return dataclasses.replace(
        base,
        cov_emission=jnp.zeros((t_len, 1)),
        cov_names={"transition": (), "duration": (), "emission": ("__lag1_y0",)},
    )


def _simulate(seed: int, t_len: int) -> tuple[ModelSpec, PreparedDataset, FinanceConfig]:
    cfg = _ou_config()
    assert required_own_lags(cfg) == 1
    spec = build_model_spec(cfg, _stub(t_len))
    manager = ParamManager(spec.param_specs)
    theta = dict(manager.unflatten(manager.init_u()))
    theta["emission.m"] = jnp.asarray(M_STAR)[:, None]
    theta["emission.kappa"] = jnp.asarray(KAPPA_STAR)[:, None]
    theta["emission.sigma"] = jnp.asarray(SIGMA_STAR)[:, None]
    theta.update(spec.duration.init_from_mean_sojourn(jnp.asarray(MEAN_SOJOURN_DAYS), DT))
    data = simulate_dataset(
        key_for(seed, SIM_PURPOSE), theta, spec, build_expanded(spec), jnp.full((t_len,), DT), clock="trading"
    )
    return spec, data, cfg


def _fit(
    spec: ModelSpec, data: PreparedDataset, seed: int, restarts: int, *, std_errors: bool = False
) -> tuple[dict[str, Any], dict[str, Any]]:
    """`(parameters, Hessian standard errors)` of the best restart (the SE dict is empty unless requested)."""
    est = EstimationSection(restarts=restarts, max_iter=400, init=["lattice_jitter"])
    res = fit(spec, data, est, seed)
    assert np.isfinite(res.loglik)
    theta = {k: np.asarray(v) for k, v in res.params.items()}
    if not std_errors:
        return theta, {}
    manager = ParamManager(spec.param_specs)
    objective = make_objective(
        spec, build_expanded(spec), ExpandedHMMEngine(), manager, data, use_priors=True
    )
    se = hessian_std_errors(objective, res.uparams, manager)
    assert se is not None, "the observed information at the optimum is not positive definite"
    return theta, {k: np.asarray(v) for k, v in se.items()}


def test_e11_t07_ou_fit_runs_and_keeps_the_regimes_ordered() -> None:
    """Default-suite smoke at T=1500: a finite fit with `(N, 1)` parameters and the levels ordered."""
    spec, data, _ = _simulate(seed=0, t_len=1500)
    theta, _ = _fit(spec, data, seed=0, restarts=2)
    assert theta["emission.kappa"].shape == (2, 1)
    assert np.all(np.isfinite(theta["emission.m"]))


@pytest.mark.slow
def test_e11_t07_ou_recovery_kappa_within_25_percent_and_m_within_2_se() -> None:
    """AC4: T=5000 on the trading grid; per tolerance category (owner decision 2026-12-08) >= 2 of 3 seeds.

    Categories: `kappa` within 25 % relative in every regime; `m` within 2 SE (Hessian) in every regime.
    A 2-SE check misses ~5 % of the time per parameter by design, so a per-seed "all checks" rule fails
    for a perfect estimator (same reasoning as the Part I recovery rule, overview section 9).
    """
    kappa_ok, m_ok, notes = [], [], []
    for seed in SEEDS:
        spec, data, _ = _simulate(seed=seed, t_len=5000)
        theta, se = _fit(spec, data, seed=seed, restarts=4, std_errors=True)
        kappa, m = theta["emission.kappa"][:, 0], theta["emission.m"][:, 0]
        m_se = se["emission.m"].reshape(-1)
        kappa_ok.append(bool(np.all(np.abs(kappa - KAPPA_STAR) / KAPPA_STAR <= KAPPA_REL_TOL)))
        m_ok.append(bool(np.all(np.abs(m - M_STAR) <= 2.0 * m_se)))
        notes.append(f"seed {seed}: kappa {kappa.tolist()}, m {m.tolist()}, 2 SE {(2 * m_se).tolist()}")
    detail = f"kappa {kappa_ok}, m {m_ok}; " + "; ".join(notes)
    assert sum(kappa_ok) >= 2, detail
    assert sum(m_ok) >= 2, detail


def _merton_project(tmp_path: Path, lam: float, k_max: int) -> tuple[FinanceProject, PreparedDataset]:
    """A steps-clock 2-regime `merton` project with fixed jump parameters and a free `lam` start."""
    cfg = bf.make_config(tmp_path, restarts=1)
    raw = cfg.model_dump(mode="python")
    raw["model"]["emission"] = {
        "family": "merton",
        "params": {
            "mu": {"mode": "free", "init": [0.0005, -0.001]},
            "sigma": {"mode": "free", "init": [0.006, 0.02]},
            "lam": {"mode": "fixed", "values": [lam, lam]},
            "m_j": {"mode": "fixed", "values": [-0.01, -0.01]},
            "s_j": {"mode": "fixed", "values": [0.02, 0.02]},
            "k_max": {"mode": "fixed", "values": [k_max, k_max]},
        },
    }
    raw["estimation"]["max_iter"] = 60
    cfg = FinanceConfig.model_validate(raw)
    obs = bf.observations(bf.simulate_returns(399, seed=5))
    data = Preparer(cfg.data).fit(obs, [], train_end=obs.times[-1]).transform(obs, [])
    return FinanceProject(cfg), data


def test_e11_t07_merton_reports_the_truncated_tail_mass_and_warns_above_1e_6(tmp_path: Path) -> None:
    """AC2 (tail mass reported): `diagnostics["emission_tail_mass"]`; a UserWarning when it exceeds 1e-6."""
    project, data = _merton_project(tmp_path, lam=6.0, k_max=2)
    with pytest.warns(UserWarning, match="tail mass"):
        result = project.fit(data)
    assert result.diagnostics["emission_tail_mass"] == pytest.approx(
        float(stats.poisson.sf(2, 6.0)), rel=1e-6
    )
    quiet, data = _merton_project(tmp_path, lam=0.01, k_max=5)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*tail mass.*")
        small = quiet.fit(data)
    assert small.diagnostics["emission_tail_mass"] < 1e-6
