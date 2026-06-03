"""
Risk engine configuration.

``RiskSettings`` subclasses :class:`trading_commons.config.BaseServiceSettings`
to inherit the shared Kafka/Redis/Telegram fields, Docker-secrets loading
(``/run/secrets/<name>`` via ``SECRET_FIELDS``), and the ``redis_url`` helper.

The ``from_yaml`` precedence logic (**env > YAML > defaults**) is inherited
from :class:`BaseServiceSettings`. As of trading-py-commons v0.2.0 the base
``from_yaml`` handles *nested* config sections (position_sizing,
portfolio_risk, var, ...) with their own ``RISK_<SECTION>__<FIELD>`` env vars
generically (arbitrary-depth recursion), so risk-engine no longer carries a
local override. The capital-affecting precedence tests run against the
inherited method.
"""

from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from trading_commons.config import BaseServiceSettings


class PositionSizingConfig(BaseSettings):
    """Position sizing configuration."""

    method: str = "atr"
    risk_per_trade_pct: float = 0.02
    atr_multiplier: float = 2.0
    max_position_pct: float = 0.20
    kelly_fraction: float = 0.25


class PortfolioRiskConfig(BaseSettings):
    """Portfolio risk limits configuration."""

    max_concentration_pct: float = 0.20
    max_correlation: float = 0.80
    max_total_exposure_pct: float = 0.95
    min_cash_pct: float = 0.05
    max_open_positions: int = 5
    max_sector_exposure_pct: float = 0.40
    max_portfolio_heat_pct: float = 0.08
    max_sector_positions: int = 2
    drawdown_threshold_pct: float = 0.10
    drawdown_size_reduction: float = 0.50
    drawdown_halt_pct: float = 0.15


class VaRConfig(BaseSettings):
    """Value at Risk configuration."""

    enabled: bool = True
    confidence: float = 0.95
    max_var_daily_pct: float = 0.05
    max_cvar_daily_pct: float = 0.08
    lookback_days: int = 252


class CapitalTemperatureConfig(BaseSettings):
    """Capital temperature gauge configuration."""

    enabled: bool = True
    max_reduction: float = 0.30
    vix_weight: float = 0.60
    hy_spread_weight: float = 0.40
    vix_floor: float = 15.0
    vix_ceiling: float = 40.0
    hy_floor: float = 3.5
    hy_ceiling: float = 8.0


class TradeRiskConfig(BaseSettings):
    """Trade-level risk configuration."""

    max_atr_pct: float = 0.05
    require_above_sma200: bool = True
    min_volume_pct: float = 0.50


class RiskSettings(BaseServiceSettings):
    """Main risk engine settings.

    Subclasses :class:`BaseServiceSettings` to inherit the shared Kafka/
    Redis/Telegram fields, Docker-secrets loading, and ``redis_url``. The
    base ``redis_host``/``redis_port``/``redis_db``/``redis_password`` and
    ``log_level`` fields are reused; risk-engine adds its TimescaleDB,
    positions-key, and nested risk-module fields.
    """

    # Redis configuration (redis_host/port/db/password inherited from base;
    # redeclared with the same defaults for clarity — risk-engine's only
    # additional Redis field is the positions key).
    redis_positions_key: str = Field(default="robinhood:positions")

    # TimescaleDB configuration
    timescale_host: str = Field(default="localhost")
    timescale_port: int = Field(default=5432)
    timescale_db: str = Field(default="market_data")
    timescale_user: str = Field(default="postgres")
    timescale_password: str = Field(default="")

    # Risk module configs (nested)
    position_sizing: PositionSizingConfig = Field(
        default_factory=PositionSizingConfig
    )
    portfolio_risk: PortfolioRiskConfig = Field(
        default_factory=PortfolioRiskConfig
    )
    var: VaRConfig = Field(default_factory=VaRConfig)
    trade_risk: TradeRiskConfig = Field(default_factory=TradeRiskConfig)
    capital_temperature: CapitalTemperatureConfig = Field(
        default_factory=CapitalTemperatureConfig
    )

    # Symbol-specific overrides
    symbol_overrides: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    # Sector groupings for concentration limits
    sector_groups: Dict[str, List[str]] = Field(default_factory=dict)

    model_config = SettingsConfigDict(
        env_prefix="RISK_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Sensitive fields loadable from Docker secrets (/run/secrets/<name>).
    # Extends the base's secret fields with risk-engine's TimescaleDB password.
    SECRET_FIELDS: ClassVar[tuple[str, ...]] = (
        "redis_password",
        "telegram_bot_token",
        "telegram_chat_id",
        "timescale_password",
    )

    def get_symbol_config(
        self, symbol: str, key: str, default: Any = None
    ) -> Any:
        """Get a config value with symbol-specific override."""
        if symbol in self.symbol_overrides:
            override = self.symbol_overrides[symbol]
            if key in override:
                return override[key]
        return default

    def get_sector_for_symbol(self, symbol: str) -> Optional[str]:
        """Look up which sector a symbol belongs to."""
        for sector, symbols in self.sector_groups.items():
            if symbol in symbols:
                return sector
        return None

    def get_max_position_pct(self, symbol: str) -> float:
        """Get max position percentage for a symbol."""
        return self.get_symbol_config(
            symbol,
            "max_position_pct",
            self.position_sizing.max_position_pct,
        )

    def get_risk_per_trade_pct(self, symbol: str) -> float:
        """Get risk per trade for a symbol (check overrides, then default)."""
        return self.get_symbol_config(
            symbol,
            "risk_per_trade_pct",
            self.position_sizing.risk_per_trade_pct,
        )


def load_settings(config_path: Optional[str] = None) -> RiskSettings:
    """
    Load risk settings.

    Priority:
    1. Environment variables (highest)
    2. YAML config file
    3. Defaults (lowest)
    """
    if config_path is None:
        # Look for config in standard locations
        search_paths = [
            Path("config/risk_config.yaml"),
            Path("/etc/risk-engine/risk_config.yaml"),
            Path.home() / ".config" / "risk-engine" / "risk_config.yaml",
        ]
        for path in search_paths:
            if path.exists():
                config_path = str(path)
                break

    if config_path:
        return RiskSettings.from_yaml(config_path)

    return RiskSettings()
