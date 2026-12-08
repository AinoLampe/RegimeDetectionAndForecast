"""Shared `ParamCfg` -> `ParamSpec` conversion of the finance emission families (E11-T07).

Only the public `hsmmkit` API is used (the library's own helper is private). Supported per parameter: `mode`,
`values`, `init`, `bounds`, `tie` and `constraint: increasing` (single series, spec shape `(N,)`). Priors are
not available for these families.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from hsmmkit.model.params.spec import ParamSpec
from hsmmkit.utils.errors import ConfigError

if TYPE_CHECKING:
    from hsmmkit.config.schema import ParamCfg
    from hsmmkit.model.params.spec import Domain
    from hsmmkit.utils.typing import Array


def broadcast(
    raw: list[float] | float | str | None, n: int, m: int, flat: bool, path: str
) -> np.ndarray | None:
    """`raw` (scalar, one per state, or one per state and series) as `(N, M)` (`(N,)` when `flat`)."""
    if raw is None:
        return None
    if isinstance(raw, str):
        raise ConfigError(f"{raw!r} is not available for this parameter", path=path)
    arr = np.atleast_1d(np.asarray(raw, dtype=np.float64))
    shape: tuple[int, ...] = (n,) if flat else (n, m)
    if arr.size == 1:
        return np.full(shape, float(arr[0]))
    if arr.size == n:
        return arr.copy() if flat else np.repeat(arr[:, None], m, axis=1)
    if arr.size == n * m and not flat:
        return arr.reshape(n, m)
    raise ConfigError(f"expected 1, {n} or {n * m} values, got {arr.size}", path=path)


def spec_from_cfg(
    name: str, cfg: ParamCfg, *, n_states: int, n_series: int, domain: Domain, default_init: float, key: str
) -> ParamSpec:
    """The `ParamSpec` of one configured parameter."""
    path = f"model.emission.params.{key}"
    if cfg.prior is not None:
        raise ConfigError("priors are not available for this family", path=f"{path}.prior")
    increasing = cfg.constraint == "increasing"
    if increasing and n_series != 1:
        raise ConfigError("constraint='increasing' needs a single series", path=f"{path}.constraint")
    shape: tuple[int, ...] = (n_states,) if increasing else (n_states, n_series)
    value = broadcast(cfg.values, n_states, n_series, increasing, f"{path}.values")
    init = broadcast(cfg.init, n_states, n_series, increasing, f"{path}.init")
    if init is None and cfg.mode != "fixed":
        init = np.full(shape, default_init)
    return ParamSpec(
        name=name,
        shape=shape,
        domain=domain,
        mode=cfg.mode,
        value=value,
        init=init,
        bounds=cfg.bounds,
        tie_group=cfg.tie,
        constraint=cfg.constraint,
    )


def col(x: Array) -> Array:
    """`(N, M)` view of a parameter (`(N,)` under `constraint: increasing` is lifted to `M = 1`)."""
    return x[:, None] if x.ndim == 1 else x
