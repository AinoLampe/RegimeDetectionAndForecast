"""regimekit: market-regime detection and forecasting, the finance application on top of `hsmmkit`."""

from importlib.metadata import version as _version

from regimekit import _register as _register  # registers the finance components in the hsmmkit registries
from regimekit.cache import Cache, SnapshotPolicy
from regimekit.config import FinanceConfig, FinanceDataSection, PriceSource
from regimekit.errors import ProviderError, RegimekitError
from regimekit.persistence import extension_payloads
from regimekit.project import FinanceProject
from regimekit.project import FinanceProject as Project
from regimekit.providers import get_provider
from regimekit.providers.source import FetchContext, make_provider
from regimekit.quality import DataQualityReport, build_quality_report
from regimekit.report import strategy_section
from regimekit.strategies import StrategyHook, make_strategy

__version__ = _version("regimekit")

__all__ = [
    "Cache",
    "DataQualityReport",
    "FetchContext",
    "FinanceConfig",
    "FinanceDataSection",
    "FinanceProject",
    "PriceSource",
    "Project",
    "ProviderError",
    "RegimekitError",
    "SnapshotPolicy",
    "StrategyHook",
    "__version__",
    "build_quality_report",
    "extension_payloads",
    "get_provider",
    "make_provider",
    "make_strategy",
    "strategy_section",
]
