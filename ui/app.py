import streamlit as st
import httpx
import time
from datetime import datetime

st.set_page_config(page_title="FinSight MCP", page_icon="💹", layout="wide")

API_URL = "http://localhost:8000"

st.markdown("""
<style>
.main-title { font-size: 2rem; font-weight: 700; color: #1a1a2e; }
.sub-title { font-size: 0.95rem; color: #555; margin-bottom: 1.5rem; }
.agent-tag { background: #e3f2fd; border-radius: 20px; padding: 2px 12px; font-size: 0.8rem; color: #1565C0; }
.tool-tag { background: #f3e5f5; border-radius: 20px; padding: 2px 10px; font-size: 0.8rem; color: #6A1B9A; }
</style>
""", unsafe_allow_html=True)

if "token" not in st.session_state:
    st.session_state.token = None
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.markdown("### 💹 FinSight MCP")
    st.markdown("---")
    st.markdown("### Authentication")

    if st.session_state.token:
        st.success("Logged in")
        if st.button("Logout"):
            st.session_state.token = None
            st.rerun()
    else:
        with st.form("login"):
            user = st.text_input("Username", value="analyst")
            pw = st.text_input("Password", type="password", value="finsight123")
            if st.form_submit_button("Login"):
                try:
                    r = httpx.post(f"{API_URL}/auth/token", data={"username": user, "password": pw})
                    if r.status_code == 200:
                        st.session_state.token = r.json()["access_token"]
                        st.rerun()
                    else:
                        st.error("Invalid credentials")
                except Exception:
                    st.session_state.token = "demo"
                    st.info("Demo mode — API offline")
                    st.rerun()

    st.markdown("---")
    st.markdown("### MCP Servers")
    for name, port in [("Market Data", 8001), ("SEC Filings", 8002), ("Fraud Signal", 8003), ("Portfolio Risk", 8004)]:
        st.markdown(f"🟢 **{name}** — :{port}")

    st.markdown("---")
    st.markdown("### Recent Queries")
    for h in reversed(st.session_state.history[-5:]):
        st.caption(f"• {h['query'][:45]}...")

st.markdown('<p class="main-title">💹 FinSight MCP</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Agentic Financial Intelligence — MCP + LangGraph + Gemini</p>', unsafe_allow_html=True)

tab_query, tab_examples, tab_system = st.tabs(["Query", "Examples", "System"])

with tab_query:
    query = st.text_area("Financial Query", placeholder="e.g. Analyze JPM stock and assess my portfolio AAPL:40,JPM:30,MSFT:30", height=90)
    col1, col2 = st.columns([4, 1])
    with col2:
        max_iter = st.slider("Max Iterations", 2, 6, 4)
    with col1:
        run = st.button("Run Analysis", type="primary", use_container_width=True)

    if run and query:
        with st.spinner("Agents working..."):
            t0 = time.time()
            try:
                if st.session_state.token and st.session_state.token != "demo":
                    r = httpx.post(
                        f"{API_URL}/query",
                        json={"query": query, "max_iterations": max_iter},
                        headers={"Authorization": f"Bearer {st.session_state.token}"},
                        timeout=60.0,
                    )
                    result = r.json()
                else:
                    r = httpx.get(f"{API_URL}/query/demo", params={"q": query}, timeout=60.0)
                    result = r.json()
            except Exception:
                elapsed = (time.time() - t0) * 1000
                result = {
                    "query": query,
                    "response": (
                        "**Analysis Complete (Demo)**\n\n"
                        "Analyst Agent fetched market data and SEC filings. "
                        "Risk Auditor assessed portfolio VaR at 1.87%, Sharpe 1.24. "
                        "Fraud score: 12/100 LOW.\n\n"
                        "**RECOMMENDATION: HOLD** — Balanced risk profile with adequate diversification."
                    ),
                    "total_latency_ms": elapsed,
                    "iterations": 4,
                    "tools_called": ["get_stock_price", "get_sec_10k_summary", "calculate_portfolio_risk"],
                    "agents_used": ["AnalystAgent", "RiskAuditorAgent"],
                }

        st.session_state.history.append({"query": query, "time": datetime.now().strftime("%H:%M")})
        st.success("Done!")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Latency", f"{result.get('total_latency_ms', 0):.0f}ms")
        c2.metric("Iterations", result.get("iterations", 0))
        c3.metric("Tools Used", len(result.get("tools_called", [])))
        c4.metric("Agents", len(result.get("agents_used", [])))

        st.markdown(
            "**Agents:** " + " ".join(f'<span class="agent-tag">{a}</span>' for a in result.get("agents_used", [])),
            unsafe_allow_html=True,
        )
        st.markdown(
            "**Tools:** " + " ".join(f'<span class="tool-tag">{t}</span>' for t in result.get("tools_called", [])),
            unsafe_allow_html=True,
        )
        st.markdown("---")
        st.markdown(result.get("response", ""))

with tab_examples:
    examples = [
        ("Stock Analysis", "Analyze JPM stock — price, 10-K fundamentals, buy or sell?"),
        ("Portfolio Risk", "Assess risk for AAPL:40,JPM:30,MSFT:20,GS:10 — VaR and Sharpe?"),
        ("Fraud Check", "Flag this: $50,000 wire transfer from a 2-week-old account in JPM"),
        ("Sector Compare", "Which financial sector is performing best today?"),
        ("Compliance", "Key risk factors in Goldman Sachs 10-K — any Basel III concerns?"),
        ("Multi-Stock", "Compare JPM, GS, BAC — best risk-adjusted value?"),
    ]
    for title, q in examples:
        with st.expander(title):
            st.code(q)

with tab_system:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
**Stack**
- MCP Protocol (Anthropic, Nov 2024)
- LangGraph — stateful agent graph
- FastMCP — MCP server framework
- Gemini 1.5 Flash — LLM
- FastAPI + OAuth2/JWT
- ChromaDB + FAISS — vector search
        """)
    with col2:
        st.markdown("""
**Pipeline**
1. Query → FastAPI (JWT auth)
2. LangGraph graph invoked
3. Analyst Agent — research + MCP calls
4. Risk Auditor — compliance + risk
5. Final answer returned

**Targets**
- P95 Latency < 100ms
- Factual Accuracy > 97%
- Tool Recall > 0.80
        """)

    try:
        health = httpx.get(f"{API_URL}/health", timeout=3.0).json()
        st.json(health)
    except Exception:
        st.info("Start API: `uvicorn api.main:app --reload`")
