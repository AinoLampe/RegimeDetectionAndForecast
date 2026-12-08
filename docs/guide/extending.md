# Extending: registering a component

Every named component is registered in `hsmmkit.plugins.REGISTRY` under a *kind* and a *name*:

| Kind | Components today |
|---|---|
| `emission` | `gbm` (here), `gaussian`, `student_t`, `product`, ... |
| `duration` | `geometric`, `negbin`, `poisson`, `gamma`, `weibull`, `lognormal`, `nonparametric` |
| `metric` | the metrics of `hsmmkit.evaluation.metrics` |
| `init` | `rolling_kmeans` (alias `rollvol_kmeans`), `lattice_jitter`, `random` |
| `covariate_forecaster` | `freeze`, `scenario`, `bootstrap`, `ar` |
| `source`, `clock`, `transform`, `preset` | empty until later tickets fill them |

Register a component with the decorator; the name is the one used in the configuration file:

```python
from hsmmkit.plugins import register


@register("init", "my_start")
def my_start(data, spec, key): ...
```

`provenance` (shown in error messages) defaults to the origin of the calling module (`hsmmkit.core`,
`regimekit`, or the extension's top-level package). Registering a name twice raises a `ConfigError`
that names both provenances; an unknown name raises a `ConfigError` listing every registered name.

An installed package can instead declare the component as an entry point of the group `hsmmkit.<kind>`
(`gbm = "regimekit.emission.gbm:GBMFamily"` in `[project.entry-points."hsmmkit.emission"]`): the registry
discovers it lazily (nothing is imported until the name is used) and reports the distribution as provenance;
a plug-in module does not call `register` itself. `regimekit` registers all its components this way
(clock `trading`, transform `log_returns`, source `provider`, emissions `gbm`/`ou`/`merton`, init `rollvol_kmeans`,
metrics `sharpe`/`max_drawdown`/`turnover`/`hit_rate`, presets `finance/dax_3state_gbm_nb` and
`finance/two_regime_sanity`); `hsmmkit plugins list` and `hsmmkit presets list` show them.

Registration through the decorator happens when the defining module is imported. Reading the registry never writes, so no locking is
needed. Extensions register components; they do not patch core objects.

## Configuration versions

The core configuration (`hsmmkit.config.schema.ProjectConfig`) has no finance vocabulary. The finance
application uses `regimekit.FinanceConfig`, schema version 2: the source of the observations is
`data.source` (`kind: provider` plus the provider options), the clock options are `data.clock_options`
(`bars_per_day`), and the preparation keys are `observation_transform` and `missing_observations`. Version-1
files (with `profile`, `data.primary`, `bars_per_day`, `initial_train_years`, ...) are migrated automatically
when loaded; the resolved dump written next to a run is always version 2. Applications extend the core schema
by subclassing its sections and registering migrations per `SCHEMA_ID` (ADR-0016).
