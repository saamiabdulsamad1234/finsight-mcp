import random
import sys
import os
from datetime import datetime, timedelta
from fastmcp import FastMCP

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

mcp = FastMCP(name="MarketDataServer")


def _base_price(ticker: str) -> float:
    seed = sum(ord(c) for c in ticker.upper())
    random.seed(seed)
    return round(random.uniform(50, 800), 2)


def _get_price_data(ticker: str) -> dict:
    try:
        from data.live_data import fetch_live_price
        result = fetch_live_price(ticker)
        if result:
            return result
    except Exception:
        pass

    price = _base_price(ticker)
    change_pct = round(random.uniform(-3.5, 3.5), 2)
    return {
        "ticker": ticker.upper(),
        "price": price,
        "change_abs": round(price * change_pct / 100, 2),
        "change_pct": change_pct,
        "volume": random.randint(1_000_000, 50_000_000),
        "market_cap_B": round(price * random.randint(500, 10000) / 1000, 1),
        "52w_high": round(price * 1.35, 2),
        "52w_low": round(price * 0.72, 2),
        "timestamp": datetime.utcnow().isoformat(),
        "source": "simulated",
    }


@mcp.tool(description="Get current stock price and market data for a ticker symbol")
def get_stock_price(ticker: str) -> dict:
    ticker = ticker.upper().strip()
    data = _get_price_data(ticker)
    data["pe_ratio"] = round(random.uniform(10, 45), 1)
    return data


@mcp.tool(description="Get historical price data for a stock over a given period")
def get_historical_prices(ticker: str, period_days: int = 30) -> dict:
    ticker = ticker.upper().strip()
    period_days = min(period_days, 365)

    try:
        from data.live_data import fetch_historical
        result = fetch_historical(ticker, period_days)
        if result:
            return result
    except Exception:
        pass

    price = _base_price(ticker)
    records = []
    for i in range(period_days, 0, -1):
        date = (datetime.utcnow() - timedelta(days=i)).strftime("%Y-%m-%d")
        price = round(price * (1 + random.uniform(-0.03, 0.03)), 2)
        records.append({
            "date": date,
            "open": round(price * random.uniform(0.99, 1.01), 2),
            "high": round(price * random.uniform(1.00, 1.03), 2),
            "low": round(price * random.uniform(0.97, 1.00), 2),
            "close": price,
            "volume": random.randint(500_000, 30_000_000),
        })

    closes = [r["close"] for r in records]
    return {
        "ticker": ticker,
        "period_days": period_days,
        "data": records,
        "summary": {
            "start_price": closes[0],
            "end_price": closes[-1],
            "return_pct": round((closes[-1] - closes[0]) / closes[0] * 100, 2),
            "volatility_pct": round((max(closes) - min(closes)) / min(closes) * 100, 2),
            "avg_volume": int(sum(r["volume"] for r in records) / len(records)),
        },
        "source": "simulated",
    }


@mcp.tool(description="Compare multiple stocks side by side")
def compare_stocks(tickers: list[str]) -> dict:
    tickers = [t.upper().strip() for t in tickers[:5]]
    comparison = [
        {
            "ticker": t,
            "price": _get_price_data(t)["price"],
            "pe_ratio": round(random.uniform(10, 45), 1),
            "market_cap_B": round(_base_price(t) * random.randint(500, 10000) / 1000, 1),
            "dividend_yield_pct": round(random.uniform(0, 4), 2),
            "beta": round(random.uniform(0.5, 2.0), 2),
            "ytd_return_pct": round(random.uniform(-20, 45), 2),
        }
        for t in tickers
    ]

    return {
        "comparison": comparison,
        "best_ytd": max(comparison, key=lambda x: x["ytd_return_pct"])["ticker"],
        "lowest_pe": min(comparison, key=lambda x: x["pe_ratio"])["ticker"],
        "timestamp": datetime.utcnow().isoformat(),
    }


@mcp.tool(description="Get market sector performance overview")
def get_sector_performance() -> dict:
    sectors = [
        "Technology", "Financials", "Healthcare", "Energy",
        "Consumer Discretionary", "Industrials", "Materials",
        "Communication Services", "Utilities", "Real Estate", "Consumer Staples",
    ]
    results = [
        {
            "sector": s,
            "1d_return_pct": round(random.uniform(-2.5, 2.5), 2),
            "1w_return_pct": round(random.uniform(-5, 5), 2),
            "1m_return_pct": round(random.uniform(-10, 12), 2),
            "ytd_return_pct": round(random.uniform(-15, 35), 2),
        }
        for s in sectors
    ]

    return {
        "sectors": sorted(results, key=lambda x: x["1d_return_pct"], reverse=True),
        "market_date": datetime.utcnow().strftime("%Y-%m-%d"),
        "best_sector_today": max(results, key=lambda x: x["1d_return_pct"])["sector"],
        "worst_sector_today": min(results, key=lambda x: x["1d_return_pct"])["sector"],
    }


if __name__ == "__main__":
    mcp.run(transport="http", port=int(os.getenv("MARKET_DATA_PORT", 8001)))
