# Migrating from `regimekit` 0.1.x / 0.2.x to 0.5.0

`regimekit` 0.5.0 is the finance application on top of the domain-neutral [`hsmmkit`](https://pypi.org/project/hsmmkit/)
library (`hsmmkit>=0.5,<0.6`). Existing **configurations** (schema 1) and **model bundles** (`.rkmodel`, bundle
version 1) keep working: nothing has to be converted by hand. This page lists every automatic change, so that you
can adopt the new names at your own pace, and the few things that do need action (Python imports, the `mcmc` extra,
`prepared.parquet` files).

Numerical results do not change: the v0.2.0 golden values are asserted bitwise by
`tests/golden/test_e10_t01_v0_2_0.py` (the `Golden` workflow regenerates them only after a documented toolchain
change).

## 1. Configuration: schema version 1 -> 2

A configuration without `schema_version: 2` is migrated in memory by `regimekit.config.migrate_1_to_2` whenever it
is loaded (`regimekit validate-config`, `fit`, ...). `regimekit validate-config <file>` writes the migrated form to
`config.resolved.yaml` next to the file, which is the easiest way to see what your configuration becomes. The
shipped `examples/configs/*.yaml` are written in the new form.

| # | Schema 1 (0.1.x / 0.2.x) | Schema 2 (0.5.0) | Note |
|---|---|---|---|
| 1 | `profile: finance` | removed | `profile: core` is rejected (`ConfigError`, path `profile`): the neutral core runs through the `hsmmkit` CLI, see [Core and finance commands](guide/cli.md) |
| 2 | `data.primary: {provider, symbols, interval, start, end, adjusted, field}` | `data.source: {kind: provider, provider, symbols, ...}` | same options, now one source kind of `hsmmkit`; other kinds (`csv`, `parquet`, ...) are core sources, see [Data sources](guide/data_sources.md) |
| 3 | covariate `provider:` + `series:` | covariate `source: {kind: provider, provider, series}` | a covariate of the finance application must use a `provider` source |
| 4 | `data.bars_per_day` | `data.clock_options.bars_per_day` | kept for the `trading` clock; with another clock a default `1` is dropped |
| 5 | `data.preparation.returns: log` | `data.preparation.observation_transform: log_returns` | `log_returns` is the transform registered by `regimekit` |
| 6 | `data.preparation.missing_returns` | `data.preparation.missing_observations` | same values |
| 7 | `evaluation.backtest.initial_train_years` | `evaluation.backtest.initial_train` | years on the `trading` / `calendar` clocks, rows on `steps`; the `_steps` variant (`initial_train_steps`) is new |
| 8 | `evaluation.backtest.rolling_years` | `evaluation.backtest.rolling_window` | as above (`rolling_window_steps`) |
| 9 | `estimation.init: [rollvol_kmeans, ...]` | `[rolling_kmeans, ...]` | the old name stays a registered alias; the restarts table column `init_strategy` is now `init_method` |
| 10 | `model.emission.family: student_t` without `scale_by_dt` | `scale_by_dt: true` made explicit | keeps the 0.2.x behaviour; an explicit `false` is preserved |
| 11 | `schema_version: 1` | `schema_version: 2` | set by the migration |

Things that are **not** migrated because they are unchanged: `model.*` (including `init_mean_sojourn_days`, which is
a finance key converted with the clock; core configurations use `init_mean_sojourn_steps`), `forecast.*`,
`evaluation.metrics`, `evaluation.strategy` (a finance section), `output.write`, `estimation.*` other than the
`init` names, `data.cache`, `data.clock`.

Two consequences worth knowing:

* The neutral `hsmmkit` CLI validates **core** configurations only. A finance configuration with a `provider`
  source or `evaluation.strategy` is validated by `regimekit validate-config`; `hsmmkit validate-config` reports
  the finance-only keys as unknown. The finance **presets** (`hsmmkit presets list`) are written in the core
  schema (a `csv` source), which is why the tutorial can run them with either CLI.
* `FinanceConfig` is the finance schema (`regimekit.FinanceConfig`); its reference is generated from the schema:
  [Configuration reference](guide/config.md). `regimekit config-schema <out.json>` exports the JSON-Schema.

## 2. Model bundles: version 1 -> 2

Bundles written by 0.1.x and 0.2.x (`<name>.rkmodel/`, `manifest.json` with `bundle_version: 1`) **load unchanged**
with `regimekit decode|forecast|simulate|stream --model` and `FinanceProject.load`; the parameters and the
log-likelihood round-trip bitwise.

| Bundle version 1 | What 0.5.0 does with it |
|---|---|
| `snapshots.json` | read as the provenance and returned by `ModelStore.load_extensions` (keyed by the library name, `hsmmkit`); a bundle saved again by 0.5.0 gets `extensions/regimekit.json` (where the data came from) |
| `profile` in the manifest | ignored |
| `init_strategy` column in the restarts table | renamed to `init_method` |
| `config.resolved.yaml` with `schema_version: 1` | migrated on load (section 1) |

Saving always writes **bundle version 2**: `provenance.json`, `extensions/<name>.json`, `package`, `package_version`
and `extensions` in the manifest, no `profile`. A version-2 bundle cannot be read by `regimekit` 0.2.x. The suffix
stays `.rkmodel` for `regimekit` (the neutral library writes `.hsmm`). A bundle with a newer `bundle_version` than the
installed library knows is rejected with a `PersistenceError`.

To upgrade a bundle in place, load it and save it again:

```python
from regimekit import Project

project = Project.from_yaml("config.yaml")   # the configuration the model was fitted with
data = project.fetch()                        # the dataset is stored in the bundle with the model
fit = Project.load("runs/old_model.rkmodel")
project.save(fit, "runs/old_model_v2.rkmodel", data)   # writes bundle version 2 with this configuration
```

`prepared.parquet` files written by 0.2.x carry the old metadata key and must be re-created with `regimekit fetch`
(or by re-running `fit`).

## 3. Python API, CLI and packaging

| 0.1.x / 0.2.x | 0.5.0 |
|---|---|
| `regimekit.model`, `engine`, `estimation`, `inference`, `evaluation`, `data`, `persistence`, `utils`, `statespace`, `plugins`, `testing` | imported from `hsmmkit` (`hsmmkit.model`, `hsmmkit.engine`, ...); `regimekit` re-exports only the finance names |
| `regimekit.finance.*` | flattened: `regimekit.providers`, `regimekit.cache`, `regimekit.clocks`, `regimekit.transforms`, `regimekit.quality`, `regimekit.strategies`, `regimekit.metrics`, `regimekit.config`, `regimekit.project`, `regimekit.cli`, ... **without** a compatibility shim |
| `regimekit.Project` | unchanged name: the finance facade (`FinanceProject`: adds `fetch`, the strategy hook and the bundle extension); the neutral `Project` is `hsmmkit.Project` |
| `RegimekitError` | alias of `hsmmkit.HsmmkitError`; `ProviderError` subclasses `hsmmkit.DataError` (exit code 5) |
| `regimekit-core` script | replaced by `hsmmkit` (every generic command: `fit`, `decode`, `forecast`, `backtest`, `compare`, `stream`, `plugins`, `presets`, `selftest`, ...); `regimekit` keeps its name and adds `fetch` |
| `SimResult.returns`, `ForecastPaths.returns`, `SimulationOutput.returns` | `values` |
| `run_backtest(...)` returning `BacktestResult.strategy` | `run_backtest(cfg, data_loader, seed, hooks)`; the trace is `BacktestResult.extras["strategy"]` (`regimekit.strategies.strategy_frame(result)`) |
| extra `mcmc` | gone: use `hsmmkit[bayes]` |
| import registers components | nothing registers on `import regimekit`: components are `hsmmkit.<kind>` entry points, discovered lazily (`hsmmkit plugins list`) |
| environment `REGIMEKIT_TYPECHECK` | unchanged for `regimekit`; `HSMMKIT_TYPECHECK` is the library's switch |

New in 0.3 - 0.5 that you may want to use: the Ornstein-Uhlenbeck and Merton jump-diffusion families
([OU and Merton](guide/families_finance.md)), `gbm` with `covariance: full` for several correlated series
([Finance emissions](guide/finance_emissions.md)), the finance presets, and everything the library gained
(batches, topology, EM/GEM/VB/MCMC, online filtering, grid selection; see the
[`hsmmkit` docs](https://pypi.org/project/hsmmkit/)).

## 4. Checklist

1. `uv add "regimekit>=0.5"` (or `pip install "regimekit>=0.5"`); `hsmmkit` is installed as a dependency.
2. `regimekit validate-config your.yaml` and read `config.resolved.yaml`; adopt the new names when convenient.
3. Replace `regimekit.finance.*` and core imports in your code (section 3).
4. Re-run `regimekit fetch` if you reuse `prepared.parquet` files; re-save bundles you want to keep as version 2.
5. Run `regimekit --offline decode ... --model old.rkmodel` on an old bundle and compare with your records: it
   reproduces the 0.2.x posterior on the same machine.
