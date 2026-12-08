# Tutorial: regimes of a DAX-like index

The script below is the whole tutorial. It runs offline on the synthetic data of the finance presets (no provider
data is downloaded or committed), takes about three minutes on a laptop CPU, and **asserts its key outputs**: CI
executes it (`tests/integration/test_e17_t05_tutorial.py`, nox session `examples`), so what you read here works.

```bash
uv run python docs/tutorials/dax_regimes.py            # temporary working directory
uv run python docs/tutorials/dax_regimes.py my_run     # keep the files (config, runs/, forecast_fan.png)
```

| Step | What it shows | Commands |
|---|---|---|
| 1 | The preset ships with `regimekit` and is written with the neutral CLI | `hsmmkit presets list`, `hsmmkit presets write finance/dax_3state_gbm_nb DIR` |
| 2 | Fit the 3-regime GBM / negative-binomial model with covariates, decode it; the turbulent (highest-volatility) regime occupies 10-40 % of the sample (the fixture's true share is about 20 %) | `hsmmkit fit`, `hsmmkit decode` (here through `hsmmkit.Project`) |
| 3 | A 20-day Monte-Carlo forecast, regime probabilities and fan chart | `hsmmkit forecast`, `hsmmkit.plot` |
| 4 | Grid model selection over the negative-binomial shape `r` | `hsmmkit compare --grid` |
| 5 | The last 200 days through the online filter, with an alert on the turbulent regime | `hsmmkit stream` |
| 6 | The finance application's own commands: `fetch` (csv provider, data-quality report) and a walk-forward backtest of the `regime_long_flat` strategy with costs | `regimekit fetch`, `regimekit backtest` |
| 7 | Two correlated indices with one shared regime process and a full covariance per regime (`gbm`, `covariance: full`) | `regimekit fit` on `examples/configs/two_index_full_cov.yaml` |

Things to know when you adapt it:

* The preset is written in the **core** schema (a `csv` source), so steps 2-5 use only `hsmmkit`; step 6 uses a
  finance configuration (a `provider` source with `evaluation.strategy`), which the `regimekit` CLI validates.
  With real data replace the `csv` source by `kind: provider` and the provider's symbols
  (`examples/configs/dax_3state_gbm_nb.yaml`).
* The online filter reads already-transformed observations, so the stream configuration only changes
  `data.preparation.observation_transform` to `identity` and the rows carry log-returns; raw covariate values are
  transformed by the filter with the fitted statistics.
* The estimation settings are cheap (2 restarts, 300 iterations, no standard errors) so the tutorial finishes
  quickly; the preset itself keeps its 4 restarts and the example configs the Appendix A values.
* `hsmmkit.plot.regimes.segments` and `.observations` do not accept datetime time axes in `hsmmkit` 0.5.0; the
  tutorial draws `regimes.probabilities` instead.

```python
--8 < --"docs/tutorials/dax_regimes.py"
```
