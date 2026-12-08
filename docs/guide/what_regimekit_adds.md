# What `regimekit` adds to `hsmmkit`

`regimekit` is the finance application of the domain-neutral [`hsmmkit`](https://pypi.org/project/hsmmkit/)
library. `hsmmkit` owns the model, the inference engines, the estimators (MAP, EM, GEM, VB, MCMC), forecasting,
evaluation, persistence, the configuration core, the plotting helpers and the CLI factory; its documentation is the
reference for every generic topic. `regimekit` owns what is specific to markets and registers it as an `hsmmkit`
plug-in (entry points `hsmmkit.<kind>` of this package; `hsmmkit plugins list` shows them, `import regimekit`
registers nothing).

| Component (kind) | Name | What it is | Documentation |
|---|---|---|---|
| clock | `trading` | Trading-day clock: `dt` in years of 252 trading days, `bars_per_day` for intraday data | [Data contracts](contracts.md) |
| transform | `log_returns` | Observation transform from price levels to log-returns | [Preparation](preparation.md) |
| source | `provider` | Market-data providers (yfinance, stooq, FRED, CBOE, tiingo, csv) with the parquet cache and snapshot replay | [Data sources](data_sources.md), [Providers and terms of service](providers.md) |
| emission | `gbm` | Geometric Brownian motion per regime (a `gaussian` subclass with drift and log-volatility links; `covariance: full` for several correlated series) | [Finance emissions](finance_emissions.md) |
| emission | `ou`, `merton` | Ornstein-Uhlenbeck and Merton jump-diffusion regimes | [OU and Merton families](families_finance.md) |
| init | `rollvol_kmeans` | Alias of the core `rolling_kmeans` (the 0.2.x name) | [Configuration reference](config.md) |
| metric | `sharpe`, `max_drawdown`, `turnover`, `hit_rate` | Strategy metrics (they `need` the strategy trace of a backtest) | [Backtesting](backtesting.md) |
| preset | `finance/dax_3state_gbm_nb`, `finance/two_regime_sanity` | Ready-to-run configurations on synthetic data: `hsmmkit presets write finance/<name> DIR` | [Tutorial](../tutorials/dax_regimes.md) |

Besides the plug-ins, the package contains the finance parts that are not registry components: `FinanceConfig`
(the finance schema, version 2, a subclass of the core `ProjectConfig`; reference: [Configuration reference](config.md)),
`FinanceProject` (`regimekit.Project`: adds `fetch`, the strategy hook and the `.rkmodel` bundle extension),
the strategies (`regime_long_flat`, `regime_target_vol`; [Backtesting](backtesting.md)), the data-quality report of
`fetch`, and the `regimekit` CLI, built with `hsmmkit.cli.app.build_app` (it adds `fetch` and the provider exit
code 5).

## Which command line to use

* `hsmmkit` runs any **core** configuration: a config without finance-only keys (`provider` sources,
  `evaluation.strategy`, `init_mean_sojourn_days`). It discovers the `regimekit` plug-ins, so the `trading` clock,
  `gbm` and the finance presets work there too.
* `regimekit` runs **finance** configurations (schema 2, with migration of schema 1) and adds `fetch`.

See [Core and finance commands](cli.md).

## Status of the MS-GARCH emission

The MS-GARCH emission (E9-T03, ADR-0022) is an **experimental spike**: it lives in `regimekit.emission.msgarch`, is
single-series, cannot simulate, forecast or score one step at a time, and is **not registered** under a config
name, so no configuration can select it. It is not part of the supported surface of 0.5.0; see
[ADR-0022](../adr/0022-in-scan-emissions.md) for scope and limits.

## Moving from 0.2.x

Configurations and bundles written by 0.1.x / 0.2.x keep working. What changed in names and imports is listed in the
[migration guide](../migration-0.2-to-0.5.md).
