"""Finance alias of an initialization method (E10-T07a): `rollvol_kmeans` is `rolling_kmeans`.

Registered through the entry point `hsmmkit.init` (`rollvol_kmeans = "regimekit.init:rollvol_kmeans_alias"`).
"""

from __future__ import annotations

from hsmmkit.estimation.init import rolling_kmeans

rollvol_kmeans_alias = rolling_kmeans
