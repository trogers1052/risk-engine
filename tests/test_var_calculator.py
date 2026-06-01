"""Tests for VaRCalculator — numpy/scipy methods (no riskfolio/skfolio required)."""

import numpy as np
import pytest

from risk_engine.config import RiskSettings
from risk_engine.calculators.var_calculator import VaRCalculator, VaRResult


@pytest.fixture
def calc():
    return VaRCalculator(RiskSettings())


class TestVaRResult:
    def test_additional_metrics_defaults_to_dict(self):
        r = VaRResult(var=0.02, cvar=0.03, confidence=0.95, method="historical")
        assert r.additional_metrics == {}

    def test_additional_metrics_preserved(self):
        r = VaRResult(var=0.02, cvar=0.03, confidence=0.95, method="historical",
                      additional_metrics={"x": 1.0})
        assert r.additional_metrics["x"] == 1.0


class TestCalculateVar:
    def test_historical_default(self, calc, multi_asset_returns):
        weights = np.array([0.4, 0.3, 0.3])
        res = calc.calculate_var(multi_asset_returns, weights)
        assert res.method == "historical"
        assert res.var >= 0
        assert res.cvar >= 0
        assert res.confidence == calc.settings.var.confidence

    def test_parametric_method(self, calc, multi_asset_returns):
        weights = np.array([0.4, 0.3, 0.3])
        res = calc.calculate_var(multi_asset_returns, weights, method="parametric")
        assert res.method == "parametric"
        assert "daily_std" in res.additional_metrics

    def test_explicit_confidence(self, calc, multi_asset_returns):
        weights = np.array([0.4, 0.3, 0.3])
        res = calc.calculate_var(multi_asset_returns, weights, confidence=0.99)
        assert res.confidence == 0.99

    def test_riskfolio_falls_back_when_unavailable(self, calc, multi_asset_returns):
        import risk_engine.calculators.var_calculator as vc
        weights = np.array([0.4, 0.3, 0.3])
        res = calc.calculate_var(multi_asset_returns, weights, method="riskfolio")
        # If riskfolio not installed, falls back to historical
        if not vc.HAS_RISKFOLIO:
            assert res.method == "historical"
        else:
            assert res.method in ("riskfolio", "historical")


class TestSymbolVar:
    def test_symbol_var(self, calc, sample_returns):
        res = calc.calculate_symbol_var(sample_returns)
        assert res.method == "historical"
        assert res.var >= 0

    def test_symbol_var_explicit_confidence(self, calc, sample_returns):
        res = calc.calculate_symbol_var(sample_returns, confidence=0.99)
        assert res.confidence == 0.99


class TestHistoricalVar:
    def test_metrics_present(self, calc, sample_returns):
        res = calc._historical_var(sample_returns, 0.95)
        assert res.volatility is not None
        assert res.max_drawdown is not None
        assert "skewness" in res.additional_metrics
        assert "kurtosis" in res.additional_metrics

    def test_zero_volatility_safe(self, calc):
        import pandas as pd
        flat = pd.Series([0.0] * 100)
        res = calc._historical_var(flat, 0.95)
        assert res.sharpe == 0


class TestParametricVar:
    def test_parametric(self, calc, sample_returns):
        res = calc._parametric_var(sample_returns, 0.95)
        assert res.method == "parametric"
        assert res.var >= 0
        assert res.cvar >= 0


class TestPortfolioRiskMetrics:
    def test_full_metrics(self, calc, multi_asset_returns):
        weights = np.array([0.4, 0.3, 0.3])
        m = calc.calculate_portfolio_risk_metrics(multi_asset_returns, weights)
        for key in ["mean_return_daily", "volatility_annual", "var_95",
                    "cvar_95", "var_99", "cvar_99", "sharpe", "sortino",
                    "max_drawdown", "skewness", "kurtosis"]:
            assert key in m


class TestMarginalVar:
    def test_marginal_var_new_symbol_in_returns(self, calc, multi_asset_returns):
        current, new = calc.calculate_marginal_var(
            multi_asset_returns,
            current_weights={"AAPL": 0.5, "GOOGL": 0.5},
            new_symbol="MSFT",
            new_weight=0.2,
        )
        assert current >= 0
        assert new >= 0

    def test_marginal_var_symbol_not_in_returns(self, calc, multi_asset_returns):
        current, new = calc.calculate_marginal_var(
            multi_asset_returns,
            current_weights={"AAPL": 0.5, "GOOGL": 0.5},
            new_symbol="TSLA",
            new_weight=0.2,
        )
        assert new == current

    def test_marginal_var_no_available_symbols(self, calc, multi_asset_returns):
        current, new = calc.calculate_marginal_var(
            multi_asset_returns,
            current_weights={"NOPE": 0.5},
            new_symbol="ALSO_NOPE",
            new_weight=0.2,
        )
        assert current == 0.0 and new == 0.0

    def test_marginal_var_explicit_confidence(self, calc, multi_asset_returns):
        current, new = calc.calculate_marginal_var(
            multi_asset_returns,
            current_weights={"AAPL": 1.0},
            new_symbol="GOOGL",
            new_weight=0.3,
            confidence=0.99,
        )
        assert current >= 0
