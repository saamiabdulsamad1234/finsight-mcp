from mcp.server.fastmcp import FastMCP

from data.providers import annual_financials, latest_10k, source_name
from data.search import search
from mcp_servers._common import reports_errors, serve

mcp = FastMCP(name="sec")


@mcp.tool()
@reports_errors
def get_annual_financials(ticker: str) -> dict:
    """Revenue, net income, total assets and equity (USD) from a company's latest 10-K, with the accession number."""
    return annual_financials(ticker)


@mcp.tool()
@reports_errors
def get_financial_ratios(ticker: str) -> dict:
    """Net margin, return on assets and return on equity, computed from the latest 10-K. Uses year-end balances, not averages."""
    f = annual_financials(ticker)
    v = f["values_usd"]

    def pct(top, bottom):
        return round(top / bottom * 100, 2) if top is not None and bottom and bottom > 0 else None

    return {
        "ticker": f["ticker"],
        "fiscal_year_end": f["fiscal_year_end"],
        "net_margin_pct": pct(v["net_income"], v["revenue"]),
        "return_on_assets_pct": pct(v["net_income"], v["total_assets"]),
        "return_on_equity_pct": pct(v["net_income"], v["stockholders_equity"]),
        "accession": f["accession"],
        "source": f["source"],
    }


@mcp.tool()
@reports_errors
def search_10k(ticker: str, query: str, limit: int = 4) -> dict:
    """Find passages in a company's latest 10-K that match a question, e.g. risk factors. Returns filing text and its URL."""
    filing = latest_10k(ticker)
    hits = search(filing["text"], query, min(max(limit, 1), 8))
    return {
        "ticker": ticker.upper(),
        "url": filing["url"],
        "filed": filing["filed"],
        "period": filing["period"],
        "results": hits,
        "retrieval": "BM25",
        "source": source_name("SEC EDGAR"),
    }


if __name__ == "__main__":
    serve(mcp, "SEC_FILING_PORT", 8002)
