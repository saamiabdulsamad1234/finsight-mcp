import asyncio
import time
import json
import random
import math
import statistics
from dataclasses import dataclass, asdict
from typing import Optional

BENCHMARK = [
    {
        "id": "mkt_001",
        "query": "What is the current price of JPM stock?",
        "expected_tools": ["get_stock_price"],
        "expected_keywords": ["JPM", "price", "$"],
        "category": "market_data",
    },
    {
        "id": "sec_001",
        "query": "What are the key risk factors in JPMorgan 10-K?",
        "expected_tools": ["get_sec_10k_summary"],
        "expected_keywords": ["risk", "credit", "capital"],
        "category": "sec_filing",
    },
    {
        "id": "fraud_001",
        "query": "Analyze: $45,000 wire in JPM from a 15-day old account",
        "expected_tools": ["analyze_transaction_fraud"],
        "expected_keywords": ["fraud", "risk", "HIGH"],
        "category": "fraud",
    },
    {
        "id": "port_001",
        "query": "Calculate risk for portfolio AAPL:40,JPM:30,MSFT:30",
        "expected_tools": ["calculate_portfolio_risk"],
        "expected_keywords": ["VaR", "Sharpe", "risk"],
        "category": "portfolio",
    },
    {
        "id": "comp_001",
        "query": "Compare JPM and GS stocks for investment",
        "expected_tools": ["get_stock_price", "get_sec_10k_summary"],
        "expected_keywords": ["JPM", "GS", "recommend"],
        "category": "comparison",
    },
]


@dataclass
class EvalResult:
    query_id: str
    category: str
    query: str
    latency_ms: float
    tools_called: list
    expected_tools: list
    response_length: int
    tool_precision: float
    tool_recall: float
    keyword_hit_rate: float
    passed: bool
    error: Optional[str] = None


def _precision_recall(called: list, expected: list) -> tuple[float, float]:
    called_s, expected_s = set(called), set(expected)
    if not expected_s:
        return 1.0, 1.0
    tp = len(called_s & expected_s)
    precision = tp / len(called_s) if called_s else 0.0
    recall = tp / len(expected_s)
    return round(precision, 3), round(recall, 3)


def _keyword_hit(response: str, keywords: list) -> float:
    if not keywords:
        return 1.0
    low = response.lower()
    return round(sum(1 for k in keywords if k.lower() in low) / len(keywords), 3)


async def run_evaluation() -> dict:
    from agents.graph import run_finsight_query

    print("\n🧪 FinSight MCP Evaluation\n" + "=" * 50)
    results = []

    for bench in BENCHMARK:
        print(f"\n[{bench['id']}] {bench['query'][:60]}...")
        try:
            t0 = time.time()
            result = await run_finsight_query(bench["query"])
            latency = (time.time() - t0) * 1000

            precision, recall = _precision_recall(result["tools_called"], bench["expected_tools"])
            kw_hit = _keyword_hit(result["response"], bench["expected_keywords"])
            passed = recall >= 0.5 and kw_hit >= 0.3

            ev = EvalResult(
                query_id=bench["id"],
                category=bench["category"],
                query=bench["query"],
                latency_ms=round(latency, 1),
                tools_called=result["tools_called"],
                expected_tools=bench["expected_tools"],
                response_length=len(result["response"]),
                tool_precision=precision,
                tool_recall=recall,
                keyword_hit_rate=kw_hit,
                passed=passed,
            )
            print(f"  {'PASS' if passed else 'FAIL'} | {latency:.0f}ms | recall={recall:.2f} | kw={kw_hit:.2f}")

        except Exception as e:
            ev = EvalResult(
                query_id=bench["id"], category=bench["category"], query=bench["query"],
                latency_ms=0, tools_called=[], expected_tools=bench["expected_tools"],
                response_length=0, tool_precision=0, tool_recall=0,
                keyword_hit_rate=0, passed=False, error=str(e),
            )
            print(f"  ERROR: {e}")

        results.append(ev)
        await asyncio.sleep(0.5)

    n = len(results)
    passed_n = sum(1 for r in results if r.passed)
    avg_lat = sum(r.latency_ms for r in results) / n
    avg_p = sum(r.tool_precision for r in results) / n
    avg_r = sum(r.tool_recall for r in results) / n
    avg_kw = sum(r.keyword_hit_rate for r in results) / n
    f1 = 2 * avg_p * avg_r / (avg_p + avg_r + 1e-9)

    summary = {
        "total": n, "passed": passed_n, "failed": n - passed_n,
        "pass_rate_pct": round(passed_n / n * 100, 1),
        "avg_latency_ms": round(avg_lat, 1),
        "avg_precision": round(avg_p, 3),
        "avg_recall": round(avg_r, 3),
        "avg_keyword_hit": round(avg_kw, 3),
        "f1_score": round(f1, 3),
        "results": [asdict(r) for r in results],
    }

    print(f"\n{'='*50}")
    print(f"Pass Rate:  {summary['pass_rate_pct']}% ({passed_n}/{n})")
    print(f"Avg Latency:{summary['avg_latency_ms']}ms")
    print(f"Precision:  {summary['avg_precision']}")
    print(f"Recall:     {summary['avg_recall']}")
    print(f"F1 Score:   {summary['f1_score']}")
    print(f"{'='*50}")

    with open("eval_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def test_mcp_servers():
    print("\n🔧 MCP Server Unit Tests\n" + "-" * 40)

    import sys
    sys.path.insert(0, ".")

    from mcp_servers.market_data_server import get_stock_price, compare_stocks
    r = get_stock_price.fn("JPM")
    assert r["ticker"] == "JPM" and r["price"] > 0
    print("PASS — market_data.get_stock_price")

    r = compare_stocks.fn(["JPM", "GS", "BAC"])
    assert len(r["comparison"]) == 3
    print("PASS — market_data.compare_stocks")

    from mcp_servers.fraud_signal_server import analyze_transaction, detect_market_manipulation
    r = analyze_transaction.fn(50000, "JPM", "WIRE", account_age_days=10)
    assert r["risk_level"] in ["HIGH", "MEDIUM", "LOW"]
    print("PASS — fraud.analyze_transaction")

    r = detect_market_manipulation.fn("AAPL", 25.0, 350.0)
    assert "manipulation_score" in r
    print("PASS — fraud.detect_market_manipulation")

    from mcp_servers.portfolio_risk_server import calculate_portfolio_risk, monte_carlo_projection
    r = calculate_portfolio_risk.fn({"AAPL": 40, "JPM": 30, "MSFT": 30}, 100000)
    assert "risk_metrics" in r and "var_1d_pct" in r["risk_metrics"]
    print("PASS — portfolio.calculate_portfolio_risk")

    r = monte_carlo_projection.fn(100000, 8.0, 15.0, 5, 100)
    assert r["outcomes"]["p50_median_usd"] > 0
    print("PASS — portfolio.monte_carlo_projection")

    from mcp_servers.sec_filing_server import get_sec_10k_summary, get_financial_ratios
    r = get_sec_10k_summary.fn("JPM", 2024)
    assert r["ticker"] == "JPM" and "key_risks" in r
    print("PASS — sec.get_sec_10k_summary")

    r = get_financial_ratios.fn("GS")
    assert "profitability" in r and "capital_adequacy" in r
    print("PASS — sec.get_financial_ratios")

    print("\nAll MCP server tests passed.")


if __name__ == "__main__":
    import sys
    if "--servers" in sys.argv:
        test_mcp_servers()
    else:
        asyncio.run(run_evaluation())
