"""Market-data provider adapters (yfinance, stooq, fred, cboe, tiingo) and their registry.

Importing a provider class registers it under its `name`.
"""

from regimekit.providers.base import DataProvider, get_provider, register, registered_providers
from regimekit.providers.cboe import CboeProvider
from regimekit.providers.csv import CsvProvider
from regimekit.providers.fred import FredProvider
from regimekit.providers.stooq import StooqProvider
from regimekit.providers.tiingo import TiingoProvider
from regimekit.providers.yfinance import YFinanceProvider

__all__ = [
    "CboeProvider",
    "CsvProvider",
    "DataProvider",
    "FredProvider",
    "StooqProvider",
    "TiingoProvider",
    "YFinanceProvider",
    "get_provider",
    "register",
    "registered_providers",
]
