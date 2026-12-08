"""E11-T09: `gbm` with `covariance: full` through config validation, the quality report and the CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hsmmkit.config.yaml_io import load_config
from hsmmkit.model.build import build_model_spec
from hsmmkit.utils.errors import ConfigError
from typer.testing import CliRunner

from examples.synthetic import write_two_index_project
from regimekit import FinanceConfig
from regimekit.cli import app
from regimekit.quality import joint_masked_summary
from tests.helpers.engine_fixtures import DT, make_dataset
from tests.helpers.two_index import full_cov_config

pytestmark = pytest.mark.finance

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "configs" / "two_index_full_cov.yaml"
_runner = CliRunner()


def test_e11_t09_full_option_builds_mu_and_chol_without_sigma() -> None:
    """The finance spec names in full mode are `emission.mu (N, M)` and `emission.chol`."""
    spec = build_model_spec(full_cov_config(), make_dataset(np.zeros((50, 2)), np.full(50, DT)))
    names = {p.name: p.shape for p in spec.param_specs}
    assert names["emission.mu"] == (2, 2)
    assert names["emission.chol"] == (2, 3)
    assert "emission.sigma" not in names
    assert spec.emission.name == "gbm"
    assert spec.emission.joint


def test_e11_t09_sigma_with_full_covariance_is_a_config_error_naming_chol() -> None:
    """`params.sigma` with `covariance: full` -> `ConfigError` that explains `chol` and the `lkj` prior."""
    data = full_cov_config().model_dump(mode="python")
    data["model"]["emission"]["params"]["sigma"] = {"mode": "free", "init": [0.1, 0.3]}
    cfg = FinanceConfig.model_validate(data)
    with pytest.raises(ConfigError, match="chol") as err:
        build_model_spec(cfg, make_dataset(np.zeros((50, 2)), np.full(50, DT)))
    assert "lkj" in str(err.value)
    assert err.value.path == "model.emission.params.sigma"


def test_e11_t09_joint_mask_summary_counts_rows_and_warns_above_five_percent() -> None:
    """Rows with any missing series are counted; > 5 % warns, <= 5 % does not."""
    mask = np.ones((100, 2), dtype=bool)
    mask[:5, 1] = False
    info, warns = joint_masked_summary(mask)
    assert info["rows"] == 5
    assert warns == []
    mask[5:7, 0] = False
    info, warns = joint_masked_summary(mask)
    assert info["rows"] == 7
    assert len(warns) == 1
    assert "7.0%" in warns[0]


def test_e11_t09_example_config_is_valid() -> None:
    """The shipped example loads: two symbols, full covariance, trading clock."""
    cfg = load_config(EXAMPLE, FinanceConfig)
    assert cfg.data.primary.symbols == ["^GDAXI", "^GSPC"]
    assert cfg.model.emission.covariance == "full"
    assert cfg.data.clock == "trading"


def test_e11_t09_cli_fit_decode_forecast_offline_has_both_series(tmp_path: Path) -> None:
    """AC3: fetch -> fit -> decode -> forecast offline; `forecast.parquet` holds both series."""
    config = write_two_index_project(tmp_path, EXAMPLE)
    out = tmp_path / "runs"
    name = load_config(config, FinanceConfig).project.name
    model = out / f"{name}.rkmodel"
    for step in (
        ("fetch", str(config)),
        ("fit", str(config)),
        ("decode", str(config), "--model", str(model)),
        ("forecast", str(config), "--model", str(model)),
    ):
        args = ["--out", str(out), *step] if step[0] == "fetch" else ["--offline", "--out", str(out), *step]
        res = _runner.invoke(app, args)
        assert res.exit_code == 0, f"{step[0]}: {res.output}"
    forecast = pd.read_parquet(out / "forecast.parquet")
    assert set(forecast["series"].unique()) == {0, 1}  # series index in config order (A = 0, B = 1)
    quality = (out / "quality.json").read_text(encoding="utf-8")
    assert '"joint_masked"' in quality


def test_e11_t09_full_covariance_with_diagonal_chol_equals_the_diagonal_gbm() -> None:
    """The Ito term uses diag(Sigma): a diagonal Cholesky factor reproduces the per-series `gbm` density."""
    import jax.numpy as jnp

    from regimekit.emission.gbm import GBMFamily

    rng = np.random.default_rng(1)
    y, dt = jnp.asarray(rng.normal(0.0, 0.01, (20, 2))), jnp.full(20, 1.0 / 252.0)
    mu, sigma = jnp.asarray([[0.08, 0.05], [-0.1, -0.05]]), jnp.asarray([[0.1, 0.15], [0.35, 0.5]])
    chol = jnp.stack([sigma[:, 0], jnp.zeros(2), sigma[:, 1]], axis=1)  # packed (L00, L10, L11)
    full = GBMFamily(covariance="full").log_prob(y, dt, {"emission.mu": mu, "emission.chol": chol}, None)
    diag = GBMFamily().log_prob(y, dt, {"emission.mu": mu, "emission.sigma": sigma}, None)
    np.testing.assert_allclose(np.asarray(full), np.asarray(diag), rtol=1e-12)
