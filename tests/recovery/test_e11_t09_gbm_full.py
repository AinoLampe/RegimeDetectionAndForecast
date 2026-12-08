"""E11-T09 AC1: two-index recovery of the correlated `gbm` (shared 2-regime process, rho 0.3 / 0.8)."""

from __future__ import annotations

import numpy as np
import pytest
from hsmmkit.config.schema import EstimationSection
from hsmmkit.estimation.map import fit

from tests.helpers.two_index import RHO, SIGMA, covariances_of, simulate_full

pytestmark = [pytest.mark.finance, pytest.mark.slow]

REL_TOL = 0.15


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_e11_t09_correlation_and_variances_are_recovered_within_15_percent(seed: int) -> None:
    """T=5000, 3 seeds: the correlation and both variances of each regime within 15 % relative."""
    spec, data = simulate_full(seed, 5000)
    cfg = EstimationSection(restarts=4, max_iter=400, init=["rolling_kmeans", "lattice_jitter"])
    res = fit(spec, data, cfg, seed)
    cov = covariances_of(np.asarray(res.params["emission.chol"]))
    sd = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    rho = cov[:, 0, 1] / (sd[:, 0] * sd[:, 1])
    np.testing.assert_allclose(rho, RHO, rtol=REL_TOL, err_msg="correlation")
    np.testing.assert_allclose(sd**2, SIGMA**2, rtol=REL_TOL, err_msg="variances")
