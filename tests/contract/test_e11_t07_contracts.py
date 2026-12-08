"""E11-T07 AC3: `ou` and `merton` pass the `hsmmkit.testing` family contract under all three clocks.

The cases are built here and run through `family_contract.check_family` (not registered globally, so that the
other contract modules do not collect them). `ou` is exact and non-linear in `dt` (`scale_by_dt = False`, a
`log_prob` that depends on `dt`), so the generic `dt_scaling` check (which requires a `dt`-free density when
`scale_by_dt` is false) is replaced by `test_e11_t07_ou_density_depends_on_dt`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hsmmkit.testing import family_contract
from hsmmkit.testing.family_contract import CHECKS, FamilyCase

from regimekit.emission.merton import MertonFamily
from regimekit.emission.ou import OUFamily

pytestmark = pytest.mark.finance

CLOCKS = ("steps", "calendar", "trading")


def _ou_theta(key: jax.Array, n: int, m: int, k: int) -> dict[str, jax.Array]:
    del k
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "emission.m": jax.random.normal(k1, (n, m)),
        "emission.kappa": 1.0 + 10.0 * jax.random.uniform(k2, (n, m)),
        "emission.sigma": 0.2 + 0.5 * jax.random.uniform(k3, (n, m)),
    }


def _ou_data(key: jax.Array, t: int, m: int) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    y = 0.5 * jax.random.normal(key, (t, m))
    lag = jnp.concatenate([jnp.zeros((1, m)), y[:-1]], axis=0)
    return y, jnp.full((t,), 1.0 / 252.0), lag


def _merton_theta(key: jax.Array, n: int, m: int, k: int) -> dict[str, jax.Array]:
    del k
    ks = jax.random.split(key, 5)
    return {
        "emission.mu": 0.1 * jax.random.normal(ks[0], (n, m)),
        "emission.sigma": 0.1 + 0.2 * jax.random.uniform(ks[1], (n, m)),
        "emission.lam": 0.5 + 1.5 * jax.random.uniform(ks[2], (n, m)),
        "emission.m_j": 0.05 * jax.random.normal(ks[3], (n, m)),
        "emission.s_j": 0.02 + 0.05 * jax.random.uniform(ks[4], (n, m)),
    }


def _merton_data(key: jax.Array, t: int, m: int) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    return 0.05 * jax.random.normal(key, (t, m)), jnp.full((t,), 1.0 / 252.0), None


OU_CASE = FamilyCase(
    name="ou", factory=OUFamily, theta_factory=_ou_theta, data_factory=_ou_data, clocks=CLOCKS
)
MERTON_CASE = FamilyCase(
    name="merton", factory=MertonFamily, theta_factory=_merton_theta, data_factory=_merton_data, clocks=CLOCKS
)

PARAMS = [("merton", check) for check in CHECKS] + [
    ("ou", check) for check in CHECKS if check != "dt_scaling"
]


@pytest.mark.parametrize(("case_name", "check"), PARAMS, ids=[f"{c}-{k}" for c, k in PARAMS])
def test_e11_t07_family_contract(case_name: str, check: str) -> None:
    """AC3: every applicable check of the `hsmmkit.testing` family contract, per clock where relevant."""
    case = {"ou": OU_CASE, "merton": MERTON_CASE}[case_name]
    family_contract.check_family(case, check)


def test_e11_t07_ou_density_depends_on_dt() -> None:
    """The exact OU density is not `dt`-free (hence `scale_by_dt = False` without the generic dt check)."""
    fam, theta = OUFamily(), _ou_theta(jax.random.key(2), 2, 2, 0)
    y, dt, z = _ou_data(jax.random.key(1), 40, 2)
    assert not fam.scale_by_dt
    assert (
        np.max(
            np.abs(np.asarray(fam.log_prob(y, dt, theta, z)) - np.asarray(fam.log_prob(y, 2 * dt, theta, z)))
        )
        > 1e-3
    )
