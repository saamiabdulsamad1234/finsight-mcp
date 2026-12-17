import os
import time
import asyncio
import random
from typing import TypedDict, Annotated, Sequence, Literal
from dotenv import load_dotenv

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

load_dotenv()


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    query: str
    agent_turn: str
    iterations: int
    final_answer: str
    latency_ms: float
    tools_called: list[str]


@tool
def get_stock_price(ticker: str) -> str:
    """Get current stock price and market data for a ticker."""
    random.seed(sum(ord(c) for c in ticker.upper()))
    price = round(random.uniform(50, 800), 2)
    change = round(random.uniform(-3.5, 3.5), 2)
    pe = round(random.uniform(12, 40), 1)
    vol = random.randint(1, 50)
    return f"{ticker.upper()} — Price: ${price} | Change: {change:+.2f}% | Volume: {vol}M | PE: {pe}"


@tool
def get_sec_10k_summary(ticker: str) -> str:
    """Retrieve SEC 10-K annual filing summary."""
    filings = {
        "JPM": "JPMorgan Chase 10-K: Revenue $158.1B, Net Income $49.6B, Tier1 Capital 15.3%. Risks: credit risk, market volatility, Basel III.",
        "GS": "Goldman Sachs 10-K: Revenue $46.3B, Net Income $8.5B, Tier1 Capital 14.8%. Risks: deal flow, trading volatility.",
        "BAC": "Bank of America 10-K: Revenue $98.6B, Net Income $26.5B, Tier1 Capital 13.5%. Risks: interest rate sensitivity, CRE exposure.",
    }
    return filings.get(
        ticker.upper(),
        f"{ticker.upper()} 10-K: Strong financial performance with solid capital ratios above regulatory minimums.",
    )


@tool
def analyze_transaction_fraud(amount: float, ticker: str, transaction_type: str) -> str:
    """Analyze a financial transaction for fraud risk."""
    score = min(100, int(amount / 1000 * 10 + (30 if transaction_type == "WIRE" else 10)))
    level = "HIGH" if score > 70 else "MEDIUM" if score > 40 else "LOW"
    flag = "ESCALATE TO COMPLIANCE" if level == "HIGH" else "Standard review"
    return f"Fraud — {transaction_type} ${amount:,.0f} in {ticker}: Score {score}/100 | {level} | {flag}"


@tool
def calculate_portfolio_risk(tickers_weights: str) -> str:
    """Calculate portfolio VaR and Sharpe. Format: 'AAPL:30,JPM:40,MSFT:30'"""
    holdings = {}
    for item in tickers_weights.split(","):
        parts = item.strip().split(":")
        if len(parts) == 2:
            holdings[parts[0].upper()] = float(parts[1])

    var = round(random.uniform(1.2, 2.8), 2)
    sharpe = round(random.uniform(0.4, 1.8), 2)
    beta = round(random.uniform(0.8, 1.5), 2)
    max_w = max(holdings.values()) if holdings else 33
    conc = "HIGH" if max_w > 40 else "OK"

    summary = ", ".join(f"{t}:{w}%" for t, w in holdings.items())
    return f"Portfolio ({summary}): VaR(1d) {var}% | Sharpe {sharpe} | Beta {beta} | Concentration {conc}"


@tool
def search_financial_news(query: str) -> str:
    """Search for relevant financial news and market intelligence."""
    responses = {
        "rate": "Fed held rates at 4.25-4.5%. Markets pricing 2 cuts in 2025. Bond yields fell 12bps.",
        "bank": "Banking Q4 earnings beat estimates. NII stabilizing. Credit quality holding up.",
        "fraud": "FinCEN issued new AML/BSA guidance. Crypto transaction monitoring requirements tightened.",
        "market": "S&P 500 near all-time highs. Tech and Financials leading. VIX at 14.2.",
        "risk": "Credit risk elevated in commercial real estate. Office vacancy rates hit 20%.",
    }
    return next(
        (v for k, v in responses.items() if k in query.lower()),
        f"Markets stable. Mixed signals across sectors for query: '{query}'",
    )


TOOLS = [
    get_stock_price,
    get_sec_10k_summary,
    analyze_transaction_fraud,
    calculate_portfolio_risk,
    search_financial_news,
]

TOOL_NODE = ToolNode(TOOLS)


def _get_llm():
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        class _MockLLM:
            def bind_tools(self, tools):
                return self
            def invoke(self, messages):
                q = messages[-1].content if messages else ""
                return AIMessage(
                    content=f"[Demo] Financial analysis complete for: {q[:80]}. "
                    "Moderate risk detected. RECOMMENDATION: HOLD — balanced profile."
                )
        return _MockLLM()
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=api_key,
        temperature=0.1,
    )


def analyst_agent(state: AgentState) -> AgentState:
    llm = _get_llm().bind_tools(TOOLS)

    system = SystemMessage(content=(
        "You are a Financial Analyst Agent in FinSight MCP. "
        "Research stock prices, SEC filings, and news using your tools before making any claims. "
        "Be specific with numbers. Pass findings to the Risk Auditor when research is complete."
    ))

    t0 = time.time()
    response = llm.invoke([system] + list(state["messages"]))
    latency = (time.time() - t0) * 1000

    called = state.get("tools_called", [])
    if hasattr(response, "tool_calls") and response.tool_calls:
        called = called + [tc["name"] for tc in response.tool_calls]

    return {
        "messages": [response],
        "agent_turn": "risk_auditor",
        "iterations": state.get("iterations", 0) + 1,
        "latency_ms": state.get("latency_ms", 0) + latency,
        "tools_called": called,
    }


def risk_auditor_agent(state: AgentState) -> AgentState:
    llm = _get_llm().bind_tools(TOOLS)

    system = SystemMessage(content=(
        "You are a Risk Auditor Agent in FinSight MCP. "
        "Review the analyst's findings, run fraud checks and portfolio risk tools. "
        "Flag Basel III or AML concerns. End your response with: "
        "RECOMMENDATION: [BUY/SELL/HOLD/REVIEW] — [brief rationale]"
    ))

    t0 = time.time()
    response = llm.invoke([system] + list(state["messages"]))
    latency = (time.time() - t0) * 1000

    called = state.get("tools_called", [])
    if hasattr(response, "tool_calls") and response.tool_calls:
        called = called + [tc["name"] for tc in response.tool_calls]

    return {
        "messages": [response],
        "agent_turn": "analyst",
        "iterations": state.get("iterations", 0) + 1,
        "latency_ms": state.get("latency_ms", 0) + latency,
        "final_answer": response.content if isinstance(response.content, str) else "",
        "tools_called": called,
    }


def _route_analyst(state: AgentState) -> Literal["tools", "risk_auditor"]:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return "risk_auditor"


def _route_auditor(state: AgentState) -> Literal["tools", "end"]:
    last = state["messages"][-1]
    if state.get("iterations", 0) >= 6:
        return "end"
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return "end"


def build_graph():
    builder = StateGraph(AgentState)
    builder.add_node("analyst", analyst_agent)
    builder.add_node("risk_auditor", risk_auditor_agent)
    builder.add_node("tools", TOOL_NODE)
    builder.add_edge(START, "analyst")
    builder.add_conditional_edges("analyst", _route_analyst, {"tools": "tools", "risk_auditor": "risk_auditor"})
    builder.add_edge("tools", "analyst")
    builder.add_conditional_edges("risk_auditor", _route_auditor, {"tools": "tools", "end": END})
    return builder.compile()


async def run_finsight_query(query: str) -> dict:
    graph = build_graph()

    initial = {
        "messages": [HumanMessage(content=query)],
        "query": query,
        "agent_turn": "analyst",
        "iterations": 0,
        "final_answer": "",
        "latency_ms": 0.0,
        "tools_called": [],
    }

    t0 = time.time()
    final_state = await graph.ainvoke(initial)
    total_ms = (time.time() - t0) * 1000

    last_ai = next(
        (m for m in reversed(final_state["messages"]) if isinstance(m, AIMessage)), None
    )

    return {
        "query": query,
        "response": last_ai.content if last_ai else "Analysis complete.",
        "total_latency_ms": round(total_ms, 1),
        "llm_latency_ms": round(final_state.get("latency_ms", 0), 1),
        "iterations": final_state.get("iterations", 0),
        "tools_called": list(set(final_state.get("tools_called", []))),
        "agents_used": ["AnalystAgent", "RiskAuditorAgent"],
    }


if __name__ == "__main__":
    async def _demo():
        queries = [
            "Analyze JPM stock — should I invest? Check fundamentals and risk.",
            "Portfolio AAPL:40,JPM:30,MSFT:30 — assess the risk.",
        ]
        for q in queries:
            print(f"\nQuery: {q}")
            r = await run_finsight_query(q)
            print(f"Latency: {r['total_latency_ms']}ms | Tools: {r['tools_called']}")
            print(f"Response: {r['response'][:300]}...")

    asyncio.run(_demo())
