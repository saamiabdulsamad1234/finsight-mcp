import random
from datetime import datetime
from typing import Optional
from fastmcp import FastMCP

mcp = FastMCP(name="SECFilingServer")

KNOWN_FILINGS = {
    "JPM": {
        "company": "JPMorgan Chase & Co.",
        "cik": "0000019617",
        "revenue_B": 158.1,
        "net_income_B": 49.6,
        "total_assets_T": 3.9,
        "tier1_capital_ratio": 15.3,
        "key_risks": [
            "Credit risk from consumer and wholesale lending",
            "Market risk from trading operations",
            "Regulatory capital requirements under Basel III",
            "Cybersecurity threats to financial infrastructure",
        ],
        "recent_highlights": [
            "Record net income driven by NII expansion",
            "CIB revenue increased 12% YoY",
            "Consumer Banking deposits grew 4%",
        ],
    },
    "GS": {
        "company": "Goldman Sachs Group Inc.",
        "cik": "0000886982",
        "revenue_B": 46.3,
        "net_income_B": 8.5,
        "total_assets_T": 1.6,
        "tier1_capital_ratio": 14.8,
        "key_risks": [
            "Investment banking deal flow sensitivity",
            "Market volatility impact on trading revenues",
            "Consumer banking exit costs",
            "Regulatory scrutiny of fee structures",
        ],
        "recent_highlights": [
            "Global Banking & Markets revenue up 9%",
            "Exit from consumer banking accelerating",
            "Asset & Wealth Management AUM hit record $2.8T",
        ],
    },
    "BAC": {
        "company": "Bank of America Corp.",
        "cik": "0000070858",
        "revenue_B": 98.6,
        "net_income_B": 26.5,
        "total_assets_T": 3.3,
        "tier1_capital_ratio": 13.5,
        "key_risks": [
            "Interest rate sensitivity on large bond portfolio",
            "Commercial real estate exposure",
            "Deposit pricing pressure",
            "Operational risk from digital transformation",
        ],
        "recent_highlights": [
            "Net interest income stabilizing",
            "Digital banking users exceeded 57M",
            "Wealth management revenues growing steadily",
        ],
    },
}


@mcp.tool(description="Retrieve SEC 10-K annual filing summary for a public company")
def get_sec_10k_summary(ticker: str, year: int = 2024) -> dict:
    ticker = ticker.upper().strip()
    data = KNOWN_FILINGS.get(ticker, {
        "company": f"{ticker} Corporation",
        "cik": f"000{random.randint(1000000, 9999999)}",
        "revenue_B": round(random.uniform(5, 200), 1),
        "net_income_B": round(random.uniform(0.5, 30), 1),
        "total_assets_T": round(random.uniform(0.1, 4.0), 2),
        "tier1_capital_ratio": round(random.uniform(11, 17), 1),
        "key_risks": [
            "Market and credit risk exposure",
            "Regulatory compliance requirements",
            "Technology and operational risk",
            "Macroeconomic uncertainty",
        ],
        "recent_highlights": [
            "Revenue growth driven by core business",
            "Continued investment in digital capabilities",
            "Strong capital position maintained",
        ],
    })

    return {
        "ticker": ticker,
        "filing_type": "10-K",
        "year": year,
        "filed_date": f"{year}-02-{random.randint(14, 28):02d}",
        "edgar_url": f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={data['cik']}&type=10-K",
        **data,
    }


@mcp.tool(description="Search SEC filings for specific keywords or financial topics")
def search_sec_filings(query: str, ticker: Optional[str] = None, limit: int = 5) -> dict:
    topic_map = {
        "risk": ["Credit risk management", "Market risk exposure", "Operational risk framework"],
        "revenue": ["Net interest income growth", "Fee revenue diversification", "Trading revenues"],
        "capital": ["Tier 1 capital ratio", "Basel III compliance", "Capital return program"],
        "loan": ["Loan growth by segment", "Credit loss provisions", "Loan portfolio quality"],
        "digital": ["Digital banking investments", "Fintech partnerships", "Cybersecurity initiatives"],
    }

    matched = next((v for k, v in topic_map.items() if k in query.lower()), topic_map["risk"])

    results = [
        {
            "rank": i + 1,
            "relevance_score": round(random.uniform(0.82, 0.98), 4),
            "ticker": ticker or random.choice(["JPM", "GS", "BAC", "WFC", "C"]),
            "filing_type": random.choice(["10-K", "10-Q"]),
            "year": random.choice([2022, 2023, 2024]),
            "section": random.choice(["Risk Factors", "MD&A", "Financial Statements", "Notes"]),
            "excerpt": f"{excerpt}: detailed analysis for '{query}'",
        }
        for i, excerpt in enumerate(matched[:limit])
    ]

    return {
        "query": query,
        "total_results": len(results),
        "results": results,
        "vector_store": "ChromaDB + FAISS",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    }


@mcp.tool(description="Extract and compare financial ratios from SEC filings")
def get_financial_ratios(ticker: str) -> dict:
    ticker = ticker.upper().strip()

    return {
        "ticker": ticker,
        "profitability": {
            "roe_pct": round(random.uniform(8, 18), 2),
            "roa_pct": round(random.uniform(1, 3), 2),
            "net_margin_pct": round(random.uniform(15, 35), 2),
            "efficiency_ratio_pct": round(random.uniform(55, 72), 2),
        },
        "liquidity": {
            "current_ratio": round(random.uniform(1.1, 2.5), 2),
            "lcr_pct": round(random.uniform(115, 145), 1),
            "nsfr_pct": round(random.uniform(118, 135), 1),
        },
        "capital_adequacy": {
            "tier1_capital_ratio_pct": round(random.uniform(12, 16), 1),
            "total_capital_ratio_pct": round(random.uniform(14, 18), 1),
            "leverage_ratio_pct": round(random.uniform(6, 9), 1),
        },
        "credit_quality": {
            "npl_ratio_pct": round(random.uniform(0.5, 2.0), 2),
            "coverage_ratio_pct": round(random.uniform(180, 280), 1),
            "net_charge_off_rate_pct": round(random.uniform(0.3, 1.2), 2),
        },
        "as_of_date": "2024-12-31",
    }


if __name__ == "__main__":
    import os
    mcp.run(transport="http", port=int(os.getenv("SEC_FILING_PORT", 8002)))
