# risk-engine

Portfolio risk management and position sizing for an AI-assisted swing-trading
platform. The risk engine is the last line of defense before a buy signal turns
into a recommended trade: it evaluates trade-level and portfolio-level risk,
sizes positions against a **hard 2%-max-risk-per-trade cap**, and computes
stop-loss levels.

It is packaged as a Python **library** rather than a standalone daemon. The
[decision-engine](https://github.com/trogers1052/decision-engine) imports it and
calls `RiskAdapter.check_risk(...)` while processing signals; if the engine
rejects a trade or cannot run a mandatory check, the signal is blocked
(fail-closed).

This service embodies priority #1 of the platform — **PROTECT CAPITAL** — by
enforcing position sizing, concentration, exposure, drawdown, and stop-loss
discipline.

## Role / Architecture

The risk engine runs **in-process inside the decision-engine**. It reads
portfolio state and trading rules from Redis, historical prices from
TimescaleDB, and publishes risk/stop-loss alerts to Kafka.

```
decision-engine (host process)
        |  RiskAdapter.check_risk(symbol, "BUY", confidence, indicators)
        v
   RiskChecker pipeline ----------------> RiskCheckResult (approve/reject + sizing)
        |
        +-- Redis  robinhood:positions      -> current portfolio state
        +-- Redis  trading:rules:*           -> exit strategy (stop / target)
        +-- TimescaleDB market data          -> VaR / CVaR / correlation
        +-- Kafka  trading.risk-alerts       -> stop-loss & risk alerts -> alert-service -> Telegram
```

| Direction | System | Purpose |
|-----------|--------|---------|
| In  | Redis key `robinhood:positions` | Live positions (written by robinhood-sync) |
| In  | Redis keys `trading:rules:*` | Exit strategy / per-symbol rules (written by decision-engine) |
| In  | TimescaleDB (`market_data`) | Historical bars for VaR/CVaR and correlation |
| Out | Kafka topic `trading.risk-alerts` | Stop-loss set/triggered, risk-limit alerts |
| Out | Return value | `RiskCheckResult` consumed by the decision-engine |

### Risk-check pipeline

`RiskChecker` runs checks in order and short-circuits on the first failure.
Mandatory checks that cannot run (missing data) **block the trade** (fail-closed):

1. **TradeRiskCheck** — volatility (reject if ATR > 5% of price), trend (BUY only
   above the 200 SMA), and liquidity (min 50% of average volume).
2. **PortfolioRiskCheck** — max open positions, portfolio heat (total risk across
   positions), total exposure / minimum cash buffer, per-symbol concentration,
   sector concentration (count + % exposure), correlation with existing
   positions, and a drawdown circuit breaker (reduces sizing at 10% drawdown,
   halts new entries at 15%).
3. **VaRCheck** *(optional, enabled by default)* — portfolio VaR (95%, < 5% daily)
   and CVaR (95%, < 8% daily). Uses Riskfolio-Lib / skfolio when installed,
   otherwise falls back to historical simulation.
4. **PositionSizingCheck** — computes recommended and maximum share counts.

## Features

- **Hard 2% risk-per-trade cap** (`risk_per_trade_pct = 0.02`), with optional
  per-symbol overrides.
- **ATR-based and Kelly-criterion position sizing** (`PositionSizer`):
  `shares = (portfolio * risk_pct) / (ATR * multiplier)`, clamped to a maximum
  position percentage.
- **Stop-loss calculator** (`StopLossCalculator`): stop price, dollar risk,
  distance-to-stop, profit target, and trigger detection — for both existing
  positions and prospective entries.
- **Portfolio risk controls**: concentration, correlation, sector limits,
  portfolio heat, exposure/cash floor, and a drawdown circuit breaker.
- **VaR / CVaR** via Riskfolio-Lib / skfolio with a NumPy fallback.
- **Performance metrics** (`metrics.py`): Sharpe, Sortino, max drawdown, Calmar,
  annualized return/volatility (via empyrical-reloaded when available).
- **Fail-closed semantics**: missing data on a mandatory check rejects the trade.
- **NaN/Inf hardening**: non-finite indicator values are filtered from aggregate
  risk scoring.
- **Kafka alerting** that degrades gracefully to log-only when Kafka is absent.
- **Thread-safe singleton** access via `get_risk_adapter()`.

## Configuration

Configuration is loaded by `risk_engine.config.load_settings()`. Precedence is
**environment variables > YAML file > code defaults**. YAML is searched at
`config/risk_config.yaml`, `/etc/risk-engine/risk_config.yaml`, and
`~/.config/risk-engine/risk_config.yaml` unless an explicit path is passed.

Environment variables use the `RISK_` prefix; nested config uses a `__`
delimiter (e.g. `RISK_POSITION_SIZING__RISK_PER_TRADE_PCT`).

| Variable | Default | Description |
|----------|---------|-------------|
| `RISK_REDIS_HOST` | `localhost` | Redis host (portfolio + rules) |
| `RISK_REDIS_PORT` | `6379` | Redis port |
| `RISK_REDIS_DB` | `0` | Redis database number |
| `RISK_REDIS_PASSWORD` | _(none)_ | Redis password — **placeholder, set in env** |
| `RISK_REDIS_POSITIONS_KEY` | `robinhood:positions` | Redis key for positions |
| `RISK_TIMESCALE_HOST` | `localhost` | TimescaleDB host |
| `RISK_TIMESCALE_PORT` | `5432` | TimescaleDB port |
| `RISK_TIMESCALE_DB` | `market_data` | TimescaleDB database |
| `RISK_TIMESCALE_USER` | `postgres` | TimescaleDB user — **placeholder** |
| `RISK_TIMESCALE_PASSWORD` | _(empty)_ | TimescaleDB password — **placeholder, set in env** |
| `RISK_LOG_LEVEL` | `INFO` | Log level |

Key nested config groups (YAML keys / `RISK_<GROUP>__<FIELD>` env vars):

| Group | Notable defaults |
|-------|------------------|
| `position_sizing` | `method=atr`, `risk_per_trade_pct=0.02`, `atr_multiplier=2.0`, `max_position_pct=0.20`, `kelly_fraction=0.25` |
| `portfolio_risk` | `max_open_positions=5`, `max_concentration_pct=0.20`, `max_total_exposure_pct=0.95`, `min_cash_pct=0.05`, `max_sector_exposure_pct=0.40`, `max_portfolio_heat_pct=0.08`, `drawdown_threshold_pct=0.10`, `drawdown_halt_pct=0.15` |
| `var` | `enabled=true`, `confidence=0.95`, `max_var_daily_pct=0.05`, `max_cvar_daily_pct=0.08`, `lookback_days=252` |
| `trade_risk` | `max_atr_pct=0.05`, `require_above_sma200=true`, `min_volume_pct=0.50` |
| `capital_temperature` | `enabled=true`, `max_reduction=0.30`, VIX/HY-spread weighting |

`symbol_overrides` and `sector_groups` may also be supplied via YAML.

> Note: `config/risk_config.yaml` in this repo is a symlink into the
> decision-engine repo, reflecting that the two services share a single rules
> file in the production deployment.

## Running

The risk engine is normally consumed as a library by the decision-engine:

```python
from risk_engine import RiskAdapter

adapter = RiskAdapter()          # optional: config_path=..., kafka_brokers=[...]
adapter.initialize()

result = adapter.check_buy(
    symbol="AAPL",
    confidence=0.75,
    indicators={"close": 150.0, "atr_14": 3.5, "sma_200": 140.0, "volume": 1_000_000},
)

if result.passes:
    print(result.recommended_shares, result.recommended_dollar_amount)
else:
    print("Rejected:", result.reason)
```

A process-wide singleton is also available:

```python
from risk_engine.adapter import get_risk_adapter
adapter = get_risk_adapter()
```

### Docker

The image is built mainly for dependency packaging and smoke-testing (the engine
has no long-running entrypoint of its own — its `CMD` simply imports the package):

```bash
docker build -t risk-engine .
docker run --rm risk-engine          # prints "Risk Engine loaded successfully"
```

Published images: `ghcr.io/trogers1052/risk-engine:latest` (multi-arch
`linux/amd64,linux/arm64`).

## Testing

```bash
pip install -e ".[dev]"     # or: pip install -r requirements.txt && pip install pytest pytest-cov
pytest tests/ -v --tb=short
```

The suite covers the adapter, checker pipeline, individual checks, calculators
(position sizing, stop loss, metrics, VaR), models, config loading/precedence,
and the Redis/TimescaleDB data clients (~260 tests).

## Project layout

```
risk_engine/
├── adapter.py            # RiskAdapter — decision-engine integration + singleton
├── checker.py            # RiskChecker — orchestrates the check pipeline
├── config.py             # RiskSettings (pydantic-settings) + YAML/env loading
├── checks/
│   ├── base.py           # RiskCheck ABC + RiskCheckContext
│   ├── trade_risk.py     # volatility / trend / liquidity
│   ├── portfolio_risk.py # concentration, exposure, sector, heat, drawdown
│   ├── position_sizing.py# ATR / Kelly sizing check
│   └── var_check.py      # VaR / CVaR check
├── calculators/
│   ├── position_sizer.py # ATR + Kelly sizing math
│   ├── stop_loss.py      # stop / target / trigger calculations
│   ├── metrics.py        # Sharpe, Sortino, drawdown, Calmar
│   └── var_calculator.py # VaR / CVaR (Riskfolio / skfolio / fallback)
├── models/
│   ├── portfolio.py      # Position, PortfolioState
│   └── risk_result.py    # RiskCheckResult, RiskLevel
├── data/
│   ├── portfolio_state.py# Redis positions loader
│   ├── rules_client.py   # Redis rules / exit-strategy reader
│   └── market_data.py    # TimescaleDB historical bars
└── alerts/
    └── publisher.py      # Kafka alert publisher (AlertType, AlertPublisher)
tests/                    # pytest suite
Dockerfile                # smoke-test image
pyproject.toml            # packaging, deps, tooling config
```

---

## Built with Claude Code

A large portion of this project — implementation, tests, and documentation — was written in pair-programming sessions with [Claude Code](https://claude.com/claude-code), Anthropic's agentic command-line tool.
