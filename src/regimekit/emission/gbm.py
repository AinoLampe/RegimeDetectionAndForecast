"""GBM emission: the finance alias of the core Gaussian family (E10-T06, E3-T01).

`y_t | i ~ N((mu_i(t) - sigma_i(t)**2 / 2) * dt_t, sigma_i(t)**2 * dt_t)` with the drift link
`mu_i(t) = mu_i + gamma_i . z^e_t` and the log-volatility link
`log sigma_i(t) = log sigma_i + delta_i . z^e_t`.

It is `GaussianFamily` with `scale_by_dt=True, ito_correction=True` fixed, keeping the Part I vocabulary:
parameters `emission.mu`, `emission.sigma`, config keys `mu`, `sigma`, covariate keys `drift`, `log_vol`.
v1/v2 finance configurations and 0.1.x/0.2.x bundles therefore load unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar

from hsmmkit.config.schema import EmissionCfg
from hsmmkit.model.emission.gaussian import GaussianFamily
from hsmmkit.model.params import ParamSpec
from hsmmkit.plugins import register
from hsmmkit.utils.errors import ConfigError


@register("emission", "gbm")
@dataclass(frozen=True)
class GBMFamily(GaussianFamily):
    """Per-state geometric Brownian motion emission (Gaussian log-returns)."""

    name: str = "gbm"
    scale_by_dt: bool = True
    ito_correction: bool = True

    mean_param: ClassVar[str] = "mu"
    scale_param: ClassVar[str] = "sigma"
    mean_cov_key: ClassVar[str] = "drift"
    scale_cov_key: ClassVar[str] = "log_vol"
    default_scale: ClassVar[float] = 0.1
    fixed_options: ClassVar[bool] = True

    @classmethod
    def from_config(
        cls, cfg: EmissionCfg, n_states: int, n_series: int, cov_names: tuple[str, ...]
    ) -> tuple[GaussianFamily, tuple[ParamSpec, ...]]:
        """Map `model.emission` to the family; `covariance: full` adds `emission.mu (N, M)` + `emission.chol`.

        In `full` mode there is no `sigma`: the per-state covariance is `Sigma_i = L_i L_i^T` with the packed
        Cholesky factor `emission.chol` (config `params.chol`, optionally with an `lkj` prior). The Ito term
        uses `diag(Sigma_i)`. Several series share one regime process (E11-T09).
        """
        if cfg.covariance != "full":
            return super().from_config(cfg, n_states, n_series, cov_names)
        if "sigma" in cfg.params:
            raise ConfigError(
                "params.sigma does not exist with covariance: full; the covariance of each regime is the "
                "Cholesky factor params.chol (optionally with an lkj prior), e.g. "
                "params: {mu: ..., chol: {init: [...], mode: prior, prior: {kind: lkj, eta: 2}}}",
                path="model.emission.params.sigma",
            )
        full_cfg = cfg.model_copy(update={"scale_by_dt": True, "ito_correction": True})
        family, specs = _FullGBM.from_config(full_cfg, n_states, n_series, cov_names)
        return replace(cls(), covariance="full", mean_idx=family.mean_idx, scale_idx=family.scale_idx), specs

    @property
    def drift_idx(self) -> tuple[int, ...]:
        """Columns of the emission covariates that feed the drift link."""
        return self.mean_idx

    @property
    def logvol_idx(self) -> tuple[int, ...]:
        """Columns of the emission covariates that feed the log-volatility link."""
        return self.scale_idx


@dataclass(frozen=True)
class _FullGBM(GBMFamily):
    """Configuration helper: `GBMFamily` that accepts options (not registered)."""

    fixed_options: ClassVar[bool] = False

    @classmethod
    def from_config(
        cls, cfg: EmissionCfg, n_states: int, n_series: int, cov_names: tuple[str, ...]
    ) -> tuple[GaussianFamily, tuple[ParamSpec, ...]]:
        """Use the core mapping (the `full` branch of `GaussianFamily.from_config`)."""
        return GaussianFamily.from_config.__func__(  # type: ignore[attr-defined,no-any-return]
            cls, cfg, n_states, n_series, cov_names
        )
