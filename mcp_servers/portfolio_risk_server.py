import math

import numpy as np
from mcp.server.fastmcp import FastMCP

from data.providers import clean_ticker, price_history, source_name
from data.risk import aligned_returns, beta, historical_var, max_drawdown, sharpe
from mcp_servers._common import reports_errors, serve

mcp = FastMCP(name="risk")
BENCHMARK = "SPY"


def _round(x, n=3):
    return None if x is None else round(x, n)


@mcp.tool()
@reports_errors
def calculate_portfolio_risk(
    holdings: dict[str, float], portfolio_value_usd: float = 100_000, risk_free_rate: float = 0.04
) -> dict:
    """Historical one-day 95% VaR, Sharpe, beta to SPY and drawdown from one year of daily prices.

    holdings maps ticker to weight in percent and must sum to 100, e.g. {"AAPL": 60, "JPM": 40}.
    """
    if not holdings or any(w <= 0 for w in holdings.values()):
        raise ValueError("holdings need positive weights")
    if abs(sum(holdings.values()) - 100) > 0.5:
        raise ValueError(f"weights must sum to 100, got {sum(holdings.values())}")
    weights = {clean_ticker(t): w for t, w in holdings.items()}
    names = list(weights)
    series = {t: price_history(t) for t in dict.fromkeys([*names, BENCHMARK])}
    dates, r = aligned_returns(series)
    cols = list(series)
    w = np.array([weights[t] for t in names]) / 100
    port = r[:, [cols.index(t) for t in names]] @ w  # rebalanced daily to target weights
    market = r[:, cols.index(BENCHMARK)]
    var = historical_var(port)
    return {
        "var_1d_95_pct": round(var * 100, 3),
        "var_1d_95_usd": round(var * portfolio_value_usd, 2),
        "annual_volatility_pct": round(float(np.std(port, ddof=1)) * math.sqrt(252) * 100, 2),
        "sharpe_ratio": _round(sharpe(port, risk_free_rate)),
        "beta_vs_spy": _round(beta(port, market)),
        "max_drawdown_pct": round(max_drawdown(port) * 100, 2),
        "largest_weight_pct": max(weights.values()),
        "assumptions": {"risk_free_rate": risk_free_rate, "days": len(port),
                        "from": dates[0], "to": dates[-1], "method": "historical simulation"},
        "source": source_name("Yahoo Finance"),
    }


@mcp.tool()
@reports_errors
def calculate_correlation(tickers: list[str]) -> dict:
    """Correlation matrix of daily returns over the past year for 2-6 tickers."""
    names = list(dict.fromkeys(clean_ticker(t) for t in tickers))[:6]
    if len(names) < 2:
        raise ValueError("need at least two different tickers")
    dates, r = aligned_returns({t: price_history(t) for t in names})
    m = np.corrcoef(r, rowvar=False)
    return {
        "correlation": {a: {b: round(float(m[i, j]), 3) for j, b in enumerate(names)}
                        for i, a in enumerate(names)},
        "days": len(dates),
        "source": source_name("Yahoo Finance"),
    }


if __name__ == "__main__":
    serve(mcp, "PORTFOLIO_RISK_PORT", 8004)
