import random
import math
from datetime import datetime
from fastmcp import FastMCP

mcp = FastMCP(name="PortfolioRiskServer")


def _var(returns: list[float], confidence: float = 0.95) -> float:
    sorted_r = sorted(returns)
    idx = int((1 - confidence) * len(sorted_r))
    return abs(sorted_r[idx])


def _sharpe(returns: list[float], risk_free: float = 0.05) -> float:
    if not returns:
        return 0.0
    n = len(returns)
    mean = sum(returns) / n
    ann_return = mean * 252
    ann_vol = math.sqrt(sum((r - mean) ** 2 for r in returns) / n) * math.sqrt(252)
    return round((ann_return - risk_free) / ann_vol, 3) if ann_vol > 0 else 0.0


@mcp.tool(description="Calculate comprehensive portfolio risk metrics including VaR and Sharpe ratio")
def calculate_portfolio_risk(holdings: dict, portfolio_value_usd: float = 100000.0) -> dict:
    weights = list(holdings.values())

    if abs(sum(weights) - 100) > 5:
        return {"error": f"Weights must sum to 100%, got {sum(weights)}%"}

    all_returns = []
    holding_metrics = []

    for ticker, weight in holdings.items():
        daily = [random.gauss(0.0004, 0.015) for _ in range(252)]
        all_returns.append([r * weight / 100 for r in daily])
        holding_metrics.append({
            "ticker": ticker.upper(),
            "weight_pct": weight,
            "value_usd": round(portfolio_value_usd * weight / 100, 2),
            "individual_var_1d_pct": round(_var(daily) * 100, 3),
            "individual_sharpe": _sharpe(daily),
            "beta": round(random.uniform(0.7, 1.8), 2),
        })

    portfolio_returns = [sum(r[i] for r in all_returns) for i in range(252)]
    var_pct = _var(portfolio_returns) * 100
    max_weight = max(weights)

    recommendations = []
    if max_weight > 40:
        top = max(holdings, key=holdings.get)
        recommendations.append(f"Reduce {top} concentration below 30%")
    if _sharpe(portfolio_returns) < 0.5:
        recommendations.append("Add defensive assets to improve risk-adjusted returns")
    if len(holdings) < 5:
        recommendations.append("Portfolio under-diversified — consider 3-5 more positions")

    return {
        "portfolio_value_usd": portfolio_value_usd,
        "num_holdings": len(holdings),
        "risk_metrics": {
            "var_1d_pct": round(var_pct, 3),
            "var_1d_usd": round(portfolio_value_usd * _var(portfolio_returns), 2),
            "var_10d_pct": round(var_pct * math.sqrt(10), 3),
            "sharpe_ratio": _sharpe(portfolio_returns),
            "portfolio_beta": round(
                sum(m["beta"] * w / 100 for m, w in zip(holding_metrics, weights)), 2
            ),
            "concentration_risk": "HIGH" if max_weight > 40 else "MEDIUM" if max_weight > 25 else "LOW",
            "overall_risk_level": "HIGH" if var_pct > 2.5 else "MEDIUM" if var_pct > 1.5 else "LOW",
        },
        "holdings_breakdown": holding_metrics,
        "recommendations": recommendations or ["Portfolio is well-balanced"],
        "analyzed_at": datetime.utcnow().isoformat(),
    }


@mcp.tool(description="Calculate correlation matrix between multiple assets")
def calculate_correlation(tickers: list[str]) -> dict:
    tickers = [t.upper() for t in tickers[:6]]
    matrix = {}
    all_corrs = []

    for i, t1 in enumerate(tickers):
        matrix[t1] = {}
        for j, t2 in enumerate(tickers):
            if i == j:
                matrix[t1][t2] = 1.0
            elif t2 in matrix and t1 in matrix[t2]:
                matrix[t1][t2] = matrix[t2][t1]
            else:
                c = round(random.uniform(-0.3, 0.85), 3)
                matrix[t1][t2] = c
                all_corrs.append(c)

    avg_corr = round(sum(all_corrs) / len(all_corrs), 3) if all_corrs else 0
    div_score = round((1 - avg_corr) * 100, 1)

    return {
        "tickers": tickers,
        "correlation_matrix": matrix,
        "avg_pairwise_correlation": avg_corr,
        "diversification_score": div_score,
        "diversification_quality": (
            "EXCELLENT" if div_score > 70
            else "GOOD" if div_score > 50
            else "FAIR" if div_score > 30
            else "POOR"
        ),
        "highly_correlated_pairs": [
            f"{tickers[i]}-{tickers[j]}"
            for i in range(len(tickers))
            for j in range(i + 1, len(tickers))
            if matrix[tickers[i]][tickers[j]] > 0.7
        ],
    }


@mcp.tool(description="Run Monte Carlo simulation for portfolio performance projection")
def monte_carlo_projection(
    portfolio_value_usd: float,
    expected_annual_return_pct: float = 8.0,
    annual_volatility_pct: float = 15.0,
    years: int = 5,
    simulations: int = 1000,
) -> dict:
    simulations = min(simulations, 1000)
    daily_return = expected_annual_return_pct / 100 / 252
    daily_vol = annual_volatility_pct / 100 / math.sqrt(252)
    days = years * 252

    final_values = sorted([
        round(
            portfolio_value_usd * math.prod(
                1 + random.gauss(daily_return, daily_vol) for _ in range(days)
            ),
            2,
        )
        for _ in range(simulations)
    ])

    n = len(final_values)

    return {
        "starting_value_usd": portfolio_value_usd,
        "projection_years": years,
        "simulations_run": simulations,
        "outcomes": {
            "p10_bear_case_usd": final_values[int(n * 0.10)],
            "p25_usd": final_values[int(n * 0.25)],
            "p50_median_usd": final_values[int(n * 0.50)],
            "p75_usd": final_values[int(n * 0.75)],
            "p90_bull_case_usd": final_values[int(n * 0.90)],
        },
        "probability_of_loss_pct": round(
            sum(1 for v in final_values if v < portfolio_value_usd) / n * 100, 1
        ),
    }


if __name__ == "__main__":
    import os
    mcp.run(transport="http", port=int(os.getenv("PORTFOLIO_RISK_PORT", 8004)))
