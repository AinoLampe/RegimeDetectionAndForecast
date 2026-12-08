"""Finance presets (E16-T06): validated configurations with a synthetic look-alike data generator.

`DAX_3STATE` is the Appendix A reference model (3 regimes, `gbm`, negative-binomial durations, VIX-like and
spread-like covariates); `TWO_REGIME` is the two-regime sanity example (Appendix E). Both read csv files
through the core `csv` source kind and write a deterministic synthetic fixture with `hsmmkit presets write`:
no provider data is shipped or redistributed (NFR-08). The real-data configurations are `examples/configs/`.

They are exposed through the entry points `hsmmkit.preset` (`finance/dax_3state_gbm_nb`,
`finance/two_regime_sanity`).
"""

from __future__ import annotations

from importlib import resources

from hsmmkit.presets import Preset

from regimekit.presets.fixtures import dax_3state_fixture, two_regime_fixture

__all__ = ["DAX_3STATE", "TWO_REGIME"]


def _yaml(name: str) -> str:
    return resources.files("regimekit.presets").joinpath(f"{name}.yaml").read_text(encoding="utf-8")


DAX_3STATE = Preset(
    "finance/dax_3state_gbm_nb",
    "Appendix A: 3 regimes, GBM emissions, negative-binomial durations, VIX-like and spread-like covariates "
    "(synthetic look-alike data).",
    _yaml("dax_3state_gbm_nb"),
    dax_3state_fixture,
)
TWO_REGIME = Preset(
    "finance/two_regime_sanity",
    "Appendix E sanity example: calm and turbulent GBM regimes on a trading-day grid (simulated data).",
    _yaml("two_regime_sanity"),
    two_regime_fixture,
)
