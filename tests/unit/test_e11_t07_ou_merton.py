"""E11-T07: the OU and Merton emission families (AC1, AC2 and their configuration/diagnostic plumbing)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hsmmkit.config.schema import EmissionCfg
from hsmmkit.plugins import REGISTRY
from hsmmkit.utils.errors import ConfigError
from scipy import stats

from regimekit.emission.gbm import GBMFamily
from regimekit.emission.merton import MertonFamily
from regimekit.emission.ou import OUFamily

pytestmark = pytest.mark.finance


def _ou_theta() -> dict[str, jax.Array]:
    return {
        "emission.m": jnp.asarray([[0.5], [-1.0]]),
        "emission.kappa": jnp.asarray([[3.0], [20.0]]),
        "emission.sigma": jnp.asarray([[0.4], [0.9]]),
    }


def _ou_ref(y: np.ndarray, lag: np.ndarray, dt: np.ndarray, theta: dict[str, jax.Array]) -> np.ndarray:
    """Closed form (float64 NumPy/scipy), with the second-order series for tiny `kappa dt`."""
    m, k, s = (np.asarray(theta[f"emission.{n}"]) for n in ("m", "kappa", "sigma"))
    x = k[None] * dt[:, None, None]
    mean = m[None] + (lag[:, None, :] - m[None]) * np.exp(-x)
    ratio = np.where(
        x > 1e-4,
        -np.expm1(-2.0 * x) / (2.0 * k[None]),
        dt[:, None, None] * (1.0 - x + 2.0 * x**2 / 3.0),
    )
    return stats.norm.logpdf(y[:, None, :], mean, s[None] * np.sqrt(ratio)).sum(-1)


@pytest.mark.parametrize("dt_value", [1.0 / 252.0, 1.0 / 52.0, 1.0, 3e-9, 1e-12])
def test_e11_t07_ou_density_matches_the_closed_form_including_the_small_kappa_dt_limit(
    dt_value: float,
) -> None:
    """AC1: OU log-density vs the NumPy closed form <= 1e-12 (relative), also at kappa*dt < 1e-8."""
    rng = np.random.default_rng(0)
    t = 30
    theta = _ou_theta()
    lag = rng.normal(0.0, 1.0, size=(t, 1))
    dt = np.full(t, dt_value)
    sd = 0.4 * np.sqrt(dt_value)
    y = lag + rng.normal(0.0, sd, size=(t, 1))
    got = np.asarray(OUFamily().log_prob(jnp.asarray(y), jnp.asarray(dt), theta, jnp.asarray(lag)))
    ref = _ou_ref(y, lag, dt, theta)
    assert np.max(np.abs(got - ref) / (1.0 + np.abs(ref))) <= 1e-12


def test_e11_t07_ou_small_kappa_dt_variance_is_continuous_across_the_switch() -> None:
    """The series branch (kappa*dt < 1e-8) joins the expm1 branch without a jump."""
    from regimekit.emission.ou import SERIES_LIMIT, ou_moments

    one = jnp.ones((1, 1))
    for factor in (1.0 - 1e-9, 1.0 + 1e-9):
        dt = jnp.asarray([SERIES_LIMIT * factor / 3.0])
        _, var = ou_moments(one, dt, one * 0.0, one * 3.0, one)
        assert float(var[0, 0, 0]) == pytest.approx(float(dt[0]) * (1.0 - 3.0 * float(dt[0])), rel=1e-12)


def test_e11_t07_ou_is_exact_not_euler_stationary_variance_is_reached_for_long_steps() -> None:
    """For kappa*dt -> infinity the transition density tends to the stationary N(m, sigma^2 / (2 kappa))."""
    theta = _ou_theta()
    fam = OUFamily()
    mean, var = fam.moments(jnp.zeros(1, dtype=jnp.int32), jnp.asarray([100.0]), theta, jnp.asarray([[7.0]]))
    assert float(mean[0, 0]) == pytest.approx(0.5, abs=1e-12)
    assert float(var[0, 0]) == pytest.approx(0.4**2 / 6.0, rel=1e-12)
    assert float(fam.stationary_sd(theta)[0, 0]) == pytest.approx(0.4 / np.sqrt(6.0))


def _merton_theta(lam: float) -> dict[str, jax.Array]:
    n = 2
    return {
        "emission.mu": jnp.asarray([[0.08], [-0.05]]),
        "emission.sigma": jnp.asarray([[0.15], [0.35]]),
        "emission.lam": jnp.full((n, 1), lam),
        "emission.m_j": jnp.asarray([[-0.03], [-0.08]]),
        "emission.s_j": jnp.asarray([[0.04], [0.1]]),
    }


def test_e11_t07_merton_with_zero_intensity_equals_gbm() -> None:
    """AC2: `lam = 0` -> the density of `gbm` (<= 1e-14 absolute)."""
    rng = np.random.default_rng(1)
    y = jnp.asarray(rng.normal(0.0, 0.01, size=(50, 1)))
    dt = jnp.asarray(rng.choice([1.0 / 252.0, 3.0 / 252.0], size=50))
    theta = _merton_theta(0.0)
    gbm = {"emission.mu": theta["emission.mu"], "emission.sigma": theta["emission.sigma"]}
    got = np.asarray(MertonFamily().log_prob(y, dt, theta, None))
    ref = np.asarray(GBMFamily().log_prob(y, dt, gbm, None))
    assert np.max(np.abs(got - ref)) <= 1e-14


def test_e11_t07_merton_matches_a_scipy_poisson_mixture_and_its_tail_mass() -> None:
    """The density is the renormalized truncated Poisson mixture; `tail_mass` is P(k > K_max)."""
    theta = _merton_theta(40.0)
    fam = MertonFamily(k_max=4)
    y = np.linspace(-0.2, 0.2, 9)[:, None]
    dt = np.full(9, 1.0 / 12.0)
    got = np.asarray(fam.log_prob(jnp.asarray(y), jnp.asarray(dt), theta, None))
    for i in range(2):
        mu, s, lam, mj, sj = (
            float(np.asarray(theta[f"emission.{n}"])[i, 0]) for n in ("mu", "sigma", "lam", "m_j", "s_j")
        )
        r = lam * dt[0]
        w = stats.poisson.pmf(np.arange(5), r)
        w = w / w.sum()
        kbar = np.exp(mj + 0.5 * sj**2) - 1.0
        dens = sum(
            w[k]
            * stats.norm.pdf(
                y[:, 0], (mu - 0.5 * s**2 - lam * kbar) * dt[0] + k * mj, np.sqrt(s**2 * dt[0] + k * sj**2)
            )
            for k in range(5)
        )
        np.testing.assert_allclose(got[:, i], np.log(dens), atol=1e-12)
    tail = np.asarray(fam.tail_mass(theta, jnp.asarray(dt)))
    np.testing.assert_allclose(
        tail[0, :, 0], stats.poisson.sf(4, np.asarray(theta["emission.lam"])[:, 0] * dt[0]), rtol=1e-9
    )
    small = np.asarray(MertonFamily().tail_mass(_merton_theta(1.0), jnp.asarray([1.0 / 252.0])))
    assert small.max() < 1e-6


def test_e11_t07_merton_is_finite_with_finite_gradients_at_zero_intensity() -> None:
    """The `lam dt = 0` branch is guarded (double where): value and gradient stay finite."""
    y, dt = jnp.asarray([[0.01], [-0.02]]), jnp.asarray([1 / 252.0, 1 / 252.0])

    def total(lam: jax.Array) -> jax.Array:
        theta = {**_merton_theta(0.0), "emission.lam": lam}
        return jnp.sum(MertonFamily().log_prob(y, dt, theta, None))

    value, grad = jax.value_and_grad(total)(jnp.zeros((2, 1)))
    assert np.isfinite(float(value))
    assert np.all(np.isfinite(np.asarray(grad)))


def _cfg(family: str, params: dict[str, dict[str, object]], **extra: object) -> EmissionCfg:
    return EmissionCfg.model_validate({"family": family, "params": params, **extra})


def test_e11_t07_families_are_registered_with_the_regimekit_provenance() -> None:
    """`ou` and `merton` are discovered through the `hsmmkit.emission` entry points."""
    prov = {e.name: e.provenance for e in REGISTRY.entries("emission")}
    assert prov["ou"] == prov["merton"] == "regimekit"


def test_e11_t07_ou_from_config_builds_specs_and_rejects_foreign_options() -> None:
    """Config -> family and specs; wrong names, covariates and priors give ConfigError with a path."""
    params = {
        "m": {"mode": "free", "init": [0.0, 1.0]},
        "kappa": {"mode": "free", "init": 5.0},
        "sigma": {"mode": "free", "init": [0.2, 0.4]},
    }
    fam, specs = OUFamily.from_config(_cfg("ou", params, ar={"p": 1}), 2, 1, ("__lag1_y",))
    assert isinstance(fam, OUFamily)
    assert {s.name: s.shape for s in specs} == {
        "emission.m": (2, 1),
        "emission.kappa": (2, 1),
        "emission.sigma": (2, 1),
    }
    assert OUFamily.lags_required(_cfg("ou", params, ar={"p": 1})) == 1
    with pytest.raises(ConfigError, match=r"params\.kappa"):
        OUFamily.from_config(
            _cfg("ou", {k: v for k, v in params.items() if k != "kappa"}, ar={"p": 1}), 2, 1, ()
        )
    with pytest.raises(ConfigError, match=r"model\.emission\.ar|ar: "):
        OUFamily.from_config(_cfg("ou", params), 2, 1, ("__lag1_y",))
    with pytest.raises(ConfigError, match="own-lag"):
        OUFamily.from_config(_cfg("ou", params, ar={"p": 1}), 2, 1, ("trend",))
    with pytest.raises(ConfigError, match="prior"):
        OUFamily.from_config(
            _cfg("ou", {**params, "m": {**params["m"], "prior": {"type": "normal", "sd": 1.0}}}, ar={"p": 1}),
            2,
            1,
            (),
        )


def test_e11_t07_merton_from_config_reads_k_max_as_a_fixed_parameter() -> None:
    """`params.k_max: {mode: fixed, values: [K, K]}` sets the truncation (default 5); bad values raise."""
    base = {
        "mu": {"mode": "free"},
        "sigma": {"mode": "free"},
        "lam": {"mode": "free"},
        "m_j": {"mode": "free"},
        "s_j": {"mode": "free"},
    }
    assert MertonFamily.from_config(_cfg("merton", base), 2, 1, ())[0].k_max == 5
    fixed = {"k_max": {"mode": "fixed", "values": [3, 3]}}
    fam, specs = MertonFamily.from_config(_cfg("merton", {**base, **fixed}), 2, 1, ())
    assert fam.k_max == 3
    assert len(specs) == 5
    for bad in (
        {"mode": "free"},
        {"mode": "fixed", "values": [3, 4]},
        {"mode": "fixed", "values": [2.5, 2.5]},
    ):
        with pytest.raises(ConfigError, match="k_max"):
            MertonFamily.from_config(_cfg("merton", {**base, "k_max": bad}), 2, 1, ())


def test_e11_t07_ou_without_own_lag_columns_raises_instead_of_assuming_zero_lags() -> None:
    """A mis-wired model (no lag covariates) fails loudly with a config path."""
    y, dt = jnp.zeros((5, 1)), jnp.full(5, 1.0 / 252.0)
    for z in (None, jnp.zeros((5, 0))):
        with pytest.raises(ConfigError, match="own-lag"):
            OUFamily().log_prob(y, dt, _ou_theta(), z)


@pytest.mark.parametrize("dt_value", [1e-12, 1e-9, 1.0 / 252.0])
def test_e11_t07_ou_log_prob_has_finite_gradients_at_tiny_kappa_dt(dt_value: float) -> None:
    """The series branch keeps the gradient wrt kappa finite (double where)."""
    lag, y, dt = jnp.full((4, 1), 0.3), jnp.full((4, 1), 0.31), jnp.full(4, dt_value)

    def total(kappa: jax.Array) -> jax.Array:
        theta = {**_ou_theta(), "emission.kappa": kappa}
        return OUFamily().log_prob(y, dt, theta, lag).sum()

    for k in (3.0, 3e3):
        grad = jax.grad(total)(jnp.full((2, 1), k))
        assert bool(jnp.all(jnp.isfinite(grad)))


def test_e11_t07_ou_two_series_density_uses_the_lags_in_series_order() -> None:
    """M = 2: the density factorizes over series with lag column j feeding series j."""
    theta = {
        "emission.m": jnp.asarray([[0.5, 0.1], [-1.0, 0.2]]),
        "emission.kappa": jnp.asarray([[3.0, 5.0], [20.0, 8.0]]),
        "emission.sigma": jnp.asarray([[0.4, 0.3], [0.9, 0.6]]),
    }
    rng = np.random.default_rng(3)
    lag, y = rng.normal(size=(6, 2)), rng.normal(size=(6, 2))
    dt = np.full(6, 1.0 / 52.0)
    both = np.asarray(OUFamily().log_prob(jnp.asarray(y), jnp.asarray(dt), theta, jnp.asarray(lag)))
    parts = 0.0
    for j in range(2):
        one = {k: v[:, j : j + 1] for k, v in theta.items()}
        parts = parts + np.asarray(
            OUFamily().log_prob(
                jnp.asarray(y[:, j : j + 1]), jnp.asarray(dt), one, jnp.asarray(lag[:, j : j + 1])
            )
        )
    np.testing.assert_allclose(both, parts, rtol=1e-12)
