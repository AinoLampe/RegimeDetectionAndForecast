# API reference

The public surface is `regimekit.Project` (see the [Python API guide](../guide/project.md)), a subclass of
`hsmmkit.Project`. Everything generic (model, engines, estimators, inference, evaluation, persistence) is the API of
the [`hsmmkit`](https://pypi.org/project/hsmmkit/) library; the pages below document what `regimekit` adds.
`regimekit` imports `hsmmkit` through its public API only (ADR-0014).

| Page | Modules |
|---|---|
| [Project and CLI](project.md) | `regimekit.project`, `regimekit.cli`, `regimekit.errors` |
| [Configuration](config.md) | `regimekit.config` |
| [Data](data.md) | `regimekit.providers`, `regimekit.cache`, `regimekit.quality`, `regimekit.clocks`, `regimekit.transforms` |
| [Evaluation](evaluation.md) | `regimekit.strategies`, `regimekit.metrics`, `regimekit.report` |
