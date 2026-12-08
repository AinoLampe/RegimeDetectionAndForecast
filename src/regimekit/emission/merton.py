"""Merton jump-diffusion emission: a Poisson mixture of Gaussians (E11-T07, FR-EM08).

For log-returns over `dt` in regime `i`, with `k ~ Poisson(lam_i dt)` jumps truncated at `K_max` and
renormalized::

    y | i, k ~ N( (mu_i - sigma_i^2 / 2 - lam_i kbar_i) dt + k m_J,i ,  sigma_i^2 dt + k s_J,i^2 ),
    kbar_i = exp(m_J,i + s_J,i^2 / 2) - 1

so the density is `logsumexp_k( log w_k + log N(...) )` with the fixed weights `w_k`. Parameters
`emission.{mu, sigma, lam, m_j, s_j}`, each `(N, M)`, annualized under `trading`/`calendar`, per step under
`steps`. `K_max` (default 5) is the fixed parameter `params.k_max: {mode: fixed, values: [K, ..., K]}`, one
entry per state (the configuration schema checks every `values` list against `n_states`).
`lam = 0` reduces to `gbm`. `tail_mass` is `P(k > K_max)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal

import jax
import jax.numpy as jnp
import numpy as np
from hsmmkit.model.dists import normal_logpdf
from hsmmkit.model.emission.base import BaseEmission, Support
from hsmmkit.model.params.spec import ParamSpec
from hsmmkit.plugins import register
from hsmmkit.utils.errors import ConfigError

from regimekit.emission._params import col, spec_from_cfg

if TYPE_CHECKING:
    from hsmmkit.config.schema import EmissionCfg
    from hsmmkit.utils.typing import Array

DEFAULT_K_MAX = 5
TAIL_WARN = 1e-6
_PARAMS: tuple[tuple[str, str, float], ...] = (
    ("mu", "real", 0.05),
    ("sigma", "positive", 0.15),
    ("lam", "positive", 1.0),
    ("m_j", "real", -0.02),
    ("s_j", "positive", 0.05),
)


@register("emission", "merton")
@dataclass(frozen=True)
class MertonFamily(BaseEmission):
    """Per-state Merton jump-diffusion log-return emission (`M` independent series)."""

    k_max: int = DEFAULT_K_MAX
    name: str = "merton"
    native_time: Literal["continuous", "discrete"] = "continuous"
    support: Support = "real"
    scale_by_dt: bool = True

    joint: ClassVar[bool] = False

    def __post_init__(self) -> None:
        """Validate `K_max`."""
        if self.k_max < 0:
            raise ConfigError(f"K_max must be >= 0, got {self.k_max}", path="model.emission.params.k_max")

    def param_specs(self, n_states: int, n_series: int, cov_names: tuple[str, ...]) -> tuple[ParamSpec, ...]:
        """Default specs (all free)."""
        del cov_names
        shape = (n_states, n_series)
        return tuple(
            ParamSpec(name=f"emission.{nm}", shape=shape, domain=dom, mode="free", init=np.full(shape, v))  # type: ignore[arg-type]
            for nm, dom, v in _PARAMS
        )

    @classmethod
    def from_config(
        cls, cfg: EmissionCfg, n_states: int, n_series: int, cov_names: tuple[str, ...]
    ) -> tuple[MertonFamily, tuple[ParamSpec, ...]]:
        """Map `model.emission` (`family: merton`) to the family and its specs."""
        if cfg.ar is not None or cfg.mixture is not None or cfg.columns or cfg.blocks:
            raise ConfigError("merton takes neither ar, mixture, columns nor blocks", path="model.emission")
        if cfg.scale_by_dt is False or cfg.ito_correction is not None or cfg.covariance != "diag":
            raise ConfigError("merton takes neither ito_correction nor covariance", path="model.emission")
        if cov_names or any(getattr(cfg.covariates, k) for k in ("mean", "log_scale", "drift", "log_vol")):
            raise ConfigError("merton takes no emission covariates", path="model.emission.covariates")
        names = {nm for nm, _, _ in _PARAMS}
        unknown = set(cfg.params) - names - {"k_max"}
        if unknown:
            raise ConfigError(
                f"unknown merton parameter(s) {sorted(unknown)}",
                path=f"model.emission.params.{sorted(unknown)[0]}",
            )
        for key in names:
            if key not in cfg.params:
                raise ConfigError(f"merton requires params.{key}", path=f"model.emission.params.{key}")
        k_max = DEFAULT_K_MAX
        if "k_max" in cfg.params:
            kc = cfg.params["k_max"]
            vals = kc.values or []
            if kc.mode != "fixed" or len(vals) != n_states or len(set(vals)) != 1 or vals[0] != int(vals[0]):
                raise ConfigError(
                    f"k_max is one fixed integer repeated per state: {{mode: fixed, values: [K]*{n_states}}}",
                    path="model.emission.params.k_max",
                )
            k_max = int(vals[0])
        specs = tuple(
            spec_from_cfg(
                f"emission.{key}",
                cfg.params[key],
                n_states=n_states,
                n_series=n_series,
                domain=dom,  # type: ignore[arg-type]
                default_init=init,
                key=key,
            )
            for key, dom, init in _PARAMS
        )
        return cls(k_max=k_max), specs

    # --- numerics ---------------------------------------------------------------------------------------

    @staticmethod
    def _theta(theta: dict[str, Array]) -> tuple[Array, Array, Array, Array, Array]:
        return tuple(col(theta[f"emission.{nm}"]) for nm, _, _ in _PARAMS)  # type: ignore[return-value]

    def _log_weights(self, lam: Array, dt: Array) -> Array:
        """`(T, N, M, K+1)` log of the truncated, renormalized Poisson(`lam dt`) pmf."""
        k = jnp.arange(self.k_max + 1, dtype=lam.dtype)
        r = (lam * dt[:, None, None])[..., None]
        pos = r > 0
        logr = jnp.log(jnp.where(pos, r, 1.0))
        raw = jnp.where(pos, k * logr - r, jnp.where(k == 0, 0.0, -jnp.inf)) - jax.scipy.special.gammaln(
            k + 1.0
        )
        return raw - jax.scipy.special.logsumexp(raw, axis=-1, keepdims=True)

    def _components(
        self, dt: Array, mu: Array, sigma: Array, lam: Array, m_j: Array, s_j: Array
    ) -> tuple[Array, Array]:
        """Mean and variance `(T, N, M, K+1)` of every jump-count component (parameters `(T|1, N|1, M)`)."""
        k = jnp.arange(self.k_max + 1, dtype=mu.dtype)
        d = dt[:, None, None]
        kbar = jnp.expm1(m_j + 0.5 * s_j**2)
        base = ((mu - 0.5 * sigma**2 - lam * kbar) * d)[..., None]
        mean = base + k * m_j[..., None]
        var = (sigma**2 * d)[..., None] + k * (s_j**2)[..., None]
        return mean, var

    def log_prob(self, y: Array, dt: Array, theta: dict[str, Array], z: Array | None) -> Array:
        """`(T, N)` log-density, summed over series."""
        del z
        mu, sigma, lam, m_j, s_j = (p[None] for p in self._theta(theta))
        mean, var = self._components(dt, mu, sigma, lam, m_j, s_j)
        comp = normal_logpdf(y[:, None, :, None], mean, jnp.sqrt(var))
        lp = jax.scipy.special.logsumexp(self._log_weights(lam, dt) + comp, axis=-1)
        return jnp.sum(lp, axis=-1)

    def cdf(self, y: Array, dt: Array, theta: dict[str, Array], z: Array | None) -> Array:
        """`(T, N, M)` mixture CDF."""
        del z
        mu, sigma, lam, m_j, s_j = (p[None] for p in self._theta(theta))
        mean, var = self._components(dt, mu, sigma, lam, m_j, s_j)
        c = jax.scipy.stats.norm.cdf((y[:, None, :, None] - mean) / jnp.sqrt(var))
        return jnp.sum(jnp.exp(self._log_weights(lam, dt)) * c, axis=-1)

    def sample(self, key: Array, regime: Array, dt: Array, theta: dict[str, Array], z: Array | None) -> Array:
        """`(T, M)` draws: jump count from the truncated pmf, then the Gaussian component."""
        del z
        mu, sigma, lam, m_j, s_j = (p[regime][:, None, :] for p in self._theta(theta))  # (T, 1, M)
        mean, var = self._components(dt, mu, sigma, lam, m_j, s_j)
        mean, var = mean[:, 0], var[:, 0]  # (T, M, K+1)
        logw = self._log_weights(lam, dt)[:, 0]
        k1, k2 = jax.random.split(key)
        kk = jax.random.categorical(k1, logw, axis=-1)  # (T, M)
        picked_mean = jnp.take_along_axis(mean, kk[..., None], axis=-1)[..., 0]
        picked_var = jnp.take_along_axis(var, kk[..., None], axis=-1)[..., 0]
        return picked_mean + jnp.sqrt(picked_var) * jax.random.normal(k2, kk.shape)

    def moments(
        self, regime: Array, dt: Array, theta: dict[str, Array], z: Array | None
    ) -> tuple[Array, Array]:
        """Analytic (untruncated) mean and variance `(T, M)` of the regime's density."""
        del z
        mu, sigma, lam, m_j, s_j = (p[regime] for p in self._theta(theta))
        d = dt[:, None]
        kbar = jnp.expm1(m_j + 0.5 * s_j**2)
        mean = (mu - 0.5 * sigma**2 - lam * kbar) * d + lam * d * m_j
        var = sigma**2 * d + lam * d * (s_j**2 + m_j**2)
        return mean, var

    def tail_mass(self, theta: dict[str, Array], dt: Array) -> Array:
        """`(T, N, M)` truncated tail `P(k > K_max)` of the Poisson(`lam dt`) jump count."""
        lam = col(theta["emission.lam"])
        r = lam[None] * dt[:, None, None]
        return jax.scipy.special.gammainc(self.k_max + 1.0, r)

    def init_carry(self) -> object:
        """No recursive carry."""
        return None

    def step_carry(self, carry: object, y_t: Array, theta: dict[str, Array]) -> object:
        """Identity."""
        del y_t, theta
        return carry
