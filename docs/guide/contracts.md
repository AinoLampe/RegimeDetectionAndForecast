# Data contracts

`PreparedDataset`, `ObservationSet` and the other frozen dataclasses are defined by `hsmmkit.data.contracts`
(see the `hsmmkit` documentation). In `regimekit`:

- the observations of a finance project are the **log-returns** of the primary price series (transform
  `log_returns`, registered by `regimekit`), `M` series wide; the price view of a source is
  `regimekit.views`;
- `PreparedDataset.clock` is the registered clock name `trading` (or `calendar`, `steps`), `dt` is in years
  (`1 / (252 * bars_per_day)` on the `trading` clock) and the covariates are lagged by their `lag`;
- `PreparedDataset.snapshot_ids` identify the cache entries the data came from (offline replay, see
  [Data providers](providers.md)).
