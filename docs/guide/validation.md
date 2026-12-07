# Validation

The parameter-recovery suite, the `selftest` command and the generic engine, estimator and contract tests are part
of `hsmmkit` (`hsmmkit.estimation.recovery`, `hsmmkit selftest`, `hsmmkit.testing`). `regimekit` validates what it
adds:

| Check | Where | When |
|---|---|---|
| v0.2.0 golden values, bitwise: prepared data, fit `uparams` and log-likelihood, posteriors, forecast samples, backtest metrics | `tests/golden/test_e10_t01_v0_2_0.py` (`Golden` workflow) | every pull request |
| The v0.2.0 model bundle loads and reproduces its log-likelihood bitwise | `tests/integration/test_e10_t09_on_hsmmkit.py` | every pull request |
| `trading` clock, `provider` source, `gbm` family and the finance metrics pass the `hsmmkit.testing` contract suites | `tests/contract/test_e10_t09_contracts.py` | every pull request |
| Two-series `sigma` recovery (`ProductEmission`, three seeds, `T = 20000`) | `tests/integration/test_e9_t01_two_series.py` (`-m slow`) | weekly |
| The Appendix A configuration runs `validate-config -> fetch (offline) -> fit -> decode -> forecast -> backtest` | `tests/integration/test_e8_t03_e2e.py` | every pull request |

Golden values depend on the CPU instruction set; they are computed with the instruction set capped to AVX2 and FMA3
(`scripts/golden_env.py`). They are regenerated only after a toolchain change and with the owner's approval.
