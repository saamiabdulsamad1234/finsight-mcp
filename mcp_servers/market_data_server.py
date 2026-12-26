from mcp.server.fastmcp import FastMCP

from data.providers import clean_ticker, price_history, source_name
from mcp_servers._common import reports_errors, serve

mcp = FastMCP(name="market")


def _quote(ticker: str) -> dict:
    bars = price_history(ticker)
    last, prev = bars[-1], bars[-2] if len(bars) > 1 else bars[-1]
    closes = [b["close"] for b in bars]
    return {
        "ticker": clean_ticker(ticker),
        "close_usd": round(last["close"], 2),
        "as_of": last["date"],
        "change_1d_pct": round((last["close"] / prev["close"] - 1) * 100, 2),
        "return_over_window_pct": round((closes[-1] / closes[0] - 1) * 100, 2),
        "window_start": bars[0]["date"],
        "window_high_usd": round(max(closes), 2),
        "window_low_usd": round(min(closes), 2),
        "volume": last["volume"],
        "source": source_name("Yahoo Finance"),
    }


@mcp.tool()
@reports_errors
def get_stock_price(ticker: str) -> dict:
    """Latest daily close, one-day change and one-year range for a ticker. Closes are adjusted for splits and dividends."""
    return _quote(ticker)


@mcp.tool()
@reports_errors
def compare_stocks(tickers: list[str]) -> dict:
    """Latest close and one-year return for 2-6 tickers side by side."""
    rows = []
    for t in tickers[:6]:
        rows.append(reports_errors(_quote)(t) | {"requested": t})
    return {"comparison": rows}


if __name__ == "__main__":
    serve(mcp, "MARKET_DATA_PORT", 8001)
