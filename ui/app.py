import os

import httpx
import streamlit as st

API = os.getenv("FINSIGHT_API_URL", "http://localhost:8000")

st.set_page_config(page_title="FinSight MCP")
st.title("FinSight MCP")
st.caption("Prices from Yahoo Finance, filings from SEC EDGAR. For information only, not investment advice.")

key = st.sidebar.text_input("API key", type="password")
query = st.text_area("Question", "Summarise JPM's latest 10-K financials and its main credit risks.")

if st.button("Ask", type="primary"):
    with st.spinner("Working"):
        try:
            r = httpx.post(f"{API}/query", json={"query": query}, headers={"X-API-Key": key}, timeout=180)
        except httpx.HTTPError as exc:
            st.error(f"Cannot reach the API at {API}: {type(exc).__name__}")
            st.stop()
    if r.status_code != 200:
        st.error(f"{r.status_code}: {r.json().get('detail', r.text)}")
        st.stop()
    result = r.json()
    if result["ungrounded_figures"]:
        st.warning("Not found in any tool result: " + ", ".join(result["ungrounded_figures"]))
    st.markdown(result["answer"].replace("$", "\\$"))
    with st.expander(f"{len(result['tool_calls'])} tool calls, {result['latency_ms'] / 1000:.1f} s"):
        st.json(result["tool_calls"])
