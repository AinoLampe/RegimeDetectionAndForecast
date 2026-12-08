"""Registration of the finance components in the `hsmmkit` registries (E10-T09, provenance `regimekit`).

Importing this module registers, in-process: the `trading` clock, the `log_returns` transform, the `provider`
source kind, the `gbm` emission, the `rollvol_kmeans` init alias and the finance metrics (`sharpe`,
`max_drawdown`, `turnover`, `hit_rate`). `regimekit/__init__.py` imports it, so `import regimekit` is enough.
(The entry-point registration of E16-T06 replaces this module.)
"""

from __future__ import annotations

from regimekit import clocks, init, metrics, transforms
from regimekit.emission import gbm, merton, ou
from regimekit.providers import source

__all__ = ["clocks", "gbm", "init", "merton", "metrics", "ou", "source", "transforms"]
