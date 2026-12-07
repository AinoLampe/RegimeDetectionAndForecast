"""Finance exceptions: `ProviderError` (exit code 5 in the `regimekit` CLI) and the `RegimekitError` alias."""

from __future__ import annotations

from hsmmkit.utils.errors import DataError, HsmmkitError

RegimekitError = HsmmkitError
"""The base error of every failure (the 0.2.x name, an alias of `HsmmkitError`)."""


class ProviderError(DataError):
    """A market-data provider failed to fetch or parse data (exit code 5 in the `regimekit` CLI)."""


__all__ = ["ProviderError", "RegimekitError"]
