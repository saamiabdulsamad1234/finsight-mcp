"""End to end: scripted LLM -> LangGraph -> real MCP servers over stdio -> fixtures."""
import json

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from agents.graph import MAX_TURNS, FinSight
from api.main import create_app


class ScriptedLLM:
    """Plays back replies. `bound` records the tools offered on each turn."""

    def __init__(self, *replies):
        self.replies, self.seen, self.bound = list(replies), [], []
        self._tools = []

    def bind_tools(self, tools):
        self._tools = sorted(t.name for t in tools)
        return self

    async def ainvoke(self, messages):
        self.seen.append(messages)
        self.bound.append(self._tools)
        self._tools = []
        reply = self.replies.pop(0)
        return reply(messages) if callable(reply) else reply


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"{name}-1"}])


def last_tool_json(messages):
    m = [m for m in messages if isinstance(m, ToolMessage)][-1]
    text = m.content if isinstance(m.content, str) else m.content[0]["text"]
    return json.loads(text)


async def test_agents_use_mcp_tools_and_answer_is_grounded():
    llm = ScriptedLLM(
        call("get_annual_financials", ticker="ACME"),
        lambda m: AIMessage(f"Net income {last_tool_json(m)['values_usd']['net_income']}"),
        call("calculate_portfolio_risk", holdings={"ACME": 100}),
        lambda m: AIMessage(f"Net income was $120M and beta is {last_tool_json(m)['beta_vs_spy']}. VaR is 99.99%."),
    )
    async with FinSight(llm) as engine:
        assert await engine.server_status() == dict.fromkeys(["market", "sec", "rules", "risk"], "up")
        out = await engine.ask("Assess ACME")
    assert [c["tool"] for c in out["tool_calls"]] == ["get_annual_financials", "calculate_portfolio_risk"]
    assert "beta is 1.5." in out["answer"]  # fixture is exactly 1.5x SPY
    assert out["ungrounded_figures"] == ["99.99"]
    assert "calculate_portfolio_risk" not in llm.bound[0]
    assert "get_annual_financials" not in llm.bound[2]


async def test_unknown_ticker_reaches_agent_as_error():
    llm = ScriptedLLM(call("get_stock_price", ticker="ZZZZ"),
                      lambda m: AIMessage(last_tool_json(m)["error"]), AIMessage("No data."))
    async with FinSight(llm) as engine:
        out = await engine.ask("Price of ZZZZ?")
    assert out["answer"] == "No data." and out["ungrounded_figures"] == []


async def test_tool_loop_is_bounded():
    loops = [call("get_stock_price", ticker="ACME") for _ in range(MAX_TURNS - 1)]
    llm = ScriptedLLM(*loops, AIMessage("stop"), AIMessage("final"))
    async with FinSight(llm) as engine:
        out = await engine.ask("loop")
    assert out["answer"] == "final" and llm.bound[MAX_TURNS - 1] == []


async def test_every_tool_over_mcp():
    cases = {
        "get_stock_price": {"ticker": "acme"},
        "compare_stocks": {"tickers": ["ACME", "ZZZZ"]},
        "get_annual_financials": {"ticker": "ACME"},
        "get_financial_ratios": {"ticker": "ACME"},
        "search_10k": {"ticker": "ACME", "query": "real estate"},
        "calculate_portfolio_risk": {"holdings": {"ACME": 60, "BETA": 40}},
        "calculate_correlation": {"tickers": ["ACME", "SPY"]},
        "screen_transaction": {"amount_usd": 45000, "transaction_type": "wire", "account_age_days": 15},
    }
    async with FinSight(ScriptedLLM()) as engine:
        sessions = {t.name: engine.sessions[s] for s, ts in engine.tools.items() for t in ts}
        assert set(sessions) == set(cases)
        got = {n: json.loads((await sessions[n].call_tool(n, a)).content[0].text) for n, a in cases.items()}
        again = json.loads((await sessions["calculate_portfolio_risk"].call_tool(
            "calculate_portfolio_risk", cases["calculate_portfolio_risk"])).content[0].text)
        bad = json.loads((await sessions["calculate_portfolio_risk"].call_tool(
            "calculate_portfolio_risk", {"holdings": {"ACME": 50}})).content[0].text)
    assert got["get_financial_ratios"]["net_margin_pct"] == 12.0
    assert got["get_financial_ratios"]["return_on_assets_pct"] == 5.0
    assert got["get_financial_ratios"]["return_on_equity_pct"] == 15.0
    assert got["calculate_correlation"]["correlation"]["ACME"]["SPY"] == 1.0
    assert "error" in got["compare_stocks"]["comparison"][1]
    assert len(got["screen_transaction"]["rules_fired"]) == 2
    assert got["calculate_portfolio_risk"] == again  # same input, same answer
    assert "sum to 100" in bad["error"]


def test_api_auth_and_errors(monkeypatch):
    monkeypatch.delenv("FINSIGHT_ALLOW_ANONYMOUS", raising=False)
    monkeypatch.setenv("FINSIGHT_API_KEYS", "k1")
    body = {"query": "Price of ACME?"}
    with TestClient(create_app(ScriptedLLM(AIMessage("x"), AIMessage("done")))) as c:
        assert c.get("/ready").json()["mcp_servers"]["risk"] == "up"
        assert c.post("/query", json=body).status_code == 401
        assert c.get("/metrics").status_code == 401
        ok = c.post("/query", json=body, headers={"X-API-Key": "k1"})
        assert ok.status_code == 200 and ok.json()["answer"] == "done"
        failed = c.post("/query", json=body, headers={"X-API-Key": "k1"})  # script exhausted
        assert failed.status_code == 502 and "pop" not in failed.text
        assert c.get("/metrics", headers={"X-API-Key": "k1"}).json()["errors"] == 1
        monkeypatch.setenv("FINSIGHT_API_KEYS", "")
        assert c.post("/query", json=body).status_code == 503


def test_no_llm_key_is_an_error_not_a_canned_answer(monkeypatch):
    monkeypatch.setenv("FINSIGHT_API_KEYS", "k1")
    with TestClient(create_app()) as c:
        r = c.post("/query", json={"query": "Price?"}, headers={"X-API-Key": "k1"})
    assert r.status_code == 503 and "GEMINI_API_KEY" in r.text
