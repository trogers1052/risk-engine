"""
Risk engine configuration.

``RiskSettings`` subclasses :class:`trading_commons.config.BaseServiceSettings`
to inherit the shared Kafka/Redis/Telegram fields, Docker-secrets loading
(``/run/secrets/<name>`` via ``SECRET_FIELDS``), and the ``redis_url`` helper.

The ``from_yaml`` precedence logic (**env > YAML > defaults**) is kept local
and unchanged: risk-engine has *nested* config sections (position_sizing,
portfolio_risk, var, ...) with their own env vars, which the base class's
flat ``from_yaml`` does not handle. The repo's verified per-field nested
flattening is preserved exactly so the capital-affecting precedence tests
stay green.
"""

import os
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from trading_commons.config import BaseServiceSettings

# Env var prefix / nested delimiter — kept in sync with ``RiskSettings``'
# ``model_config``. Used by ``from_yaml`` to detect which fields are set via
# environment so that YAML never shadows an env var (env > YAML > defaults).
_ENV_PREFIX = "RISK_"
_ENV_NESTED_DELIMITER = "__"

# YAML keys that map directly to top-level RiskSettings fields.
_TOP_LEVEL_KEYS = (
    "redis_host",
    "redis_port",
    "redis_db",
    "redis_password",
    "redis_positions_key",
    "timescale_host",
    "timescale_port",
    "timescale_db",
    "timescale_user",
    "timescale_password",
    "log_level",
)

# YAML section names that map to nested config models.
_NESTED_SECTIONS = (
    "position_sizing",
    "portfolio_risk",
    "var",
    "trade_risk",
    "capital_temperature",
)


def _top_level_env_key(field: str) -> str:
    """Env var name for a top-level field (e.g. ``RISK_REDIS_HOST``)."""
    return f"{_ENV_PREFIX}{field.upper()}"


def _nested_env_key(section: str, field: str) -> str:
    """Env var name for a nested field.

    e.g. ``RISK_POSITION_SIZING__RISK_PER_TRADE_PCT``.
    """
    return (
        f"{_ENV_PREFIX}{section.upper()}"
        f"{_ENV_NESTED_DELIMITER}{field.upper()}"
    )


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

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "RiskSettings":
        """Load settings from YAML file with environment overrides.

        Precedence is **env var > YAML > code default**, matching the project
        convention. YAML values are passed to the constructor *only* when no
        corresponding environment variable is set; for any field that has an
        env var, the YAML value is dropped so pydantic-settings' env source
        (which outranks YAML here) wins.

        Note: risk-engine keeps its own ``from_yaml`` (rather than the base
        class's flat helper) because it must handle *nested* config sections
        with their own ``RISK_<SECTION>__<FIELD>`` env vars. The verified
        per-field nested-shadowing logic below is what the capital-affecting
        precedence tests cover, so it is preserved exactly.
        """
        config_dict = {}

        if os.path.exists(yaml_path):
            with open(yaml_path, "r") as f:
                yaml_config = yaml.safe_load(f) or {}

            # Flatten nested configs for pydantic
            config_dict = cls._flatten_yaml_config(yaml_config)

        return cls(**config_dict)

    @classmethod
    def _flatten_yaml_config(cls, yaml_config: Dict) -> Dict:
        """Convert nested YAML to constructor kwargs, env vars taking priority.

        A YAML value is only emitted when its corresponding env var is unset.
        Nested sections are emitted as plain dicts (not model instances) with
        env-shadowed keys removed, so the parent settings' env source supplies
        those fields on top of the YAML-provided ones.
        """
        result: Dict[str, Any] = {}

        # Direct mappings — skip any key whose env var is set (env wins).
        for key in _TOP_LEVEL_KEYS:
            if key in yaml_config and _top_level_env_key(key) not in os.environ:
                result[key] = yaml_config[key]

        # Nested configs — drop fields whose nested env var is set, then pass
        # the remaining YAML values as a plain dict so env overrides apply.
        for section in _NESTED_SECTIONS:
            if section not in yaml_config:
                continue
            section_values = {
                field: value
                for field, value in dict(yaml_config[section]).items()
                if _nested_env_key(section, field) not in os.environ
            }
            if section_values:
                result[section] = section_values

        if "symbol_overrides" in yaml_config:
            result["symbol_overrides"] = yaml_config["symbol_overrides"]

        if "sector_groups" in yaml_config:
            result["sector_groups"] = yaml_config["sector_groups"]

        return result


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
