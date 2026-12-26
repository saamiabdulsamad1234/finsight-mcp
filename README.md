# FinSight MCP

[![CI](https://github.com/saamiabdulsamad1234/FinSight-MCP/actions/workflows/ci.yml/badge.svg)](https://github.com/saamiabdulsamad1234/FinSight-MCP/actions/workflows/ci.yml)

Answers questions about public companies and portfolios. Two LangGraph agents get their data only through MCP servers, which read SEC EDGAR and Yahoo Finance. When data is missing, the tools return an error instead of a number.

> Portfolio project. For information only, not investment advice.

```mermaid
flowchart LR
  U[Client or Streamlit] -->|X-API-Key| API[FastAPI]
  API --> A[Analyst agent]
  A -->|findings| R[Risk reviewer agent]
  A <-->|MCP| M[market: prices]
  A <-->|MCP| S[sec: 10-K figures, passage search]
  R <-->|MCP| K[risk: VaR, Sharpe, beta]
  R <-->|MCP| T[rules: transaction screening]
  R --> G[Figure check] --> API
  M & K --> Y[(Yahoo Finance)]
  S --> E[(SEC EDGAR)]
```

## What it does

| Server | Tools | Data |
|---|---|---|
| `market` | `get_stock_price`, `compare_stocks` | Daily closes, Yahoo Finance |
| `sec` | `get_annual_financials`, `get_financial_ratios`, `search_10k` | XBRL facts and 10-K text, SEC EDGAR |
| `risk` | `calculate_portfolio_risk`, `calculate_correlation` | One year of daily returns |
| `rules` | `screen_transaction` | Hand-written rules; not a trained fraud model |

- **Figure check.** Each answer lists `ungrounded_figures`: numbers that appear in no tool result. It catches invented numbers, not real numbers used wrongly.
- **Same-period financials.** All 10-K figures come from one fiscal year end, amendments win over originals, and the accession number is returned.
- **Bounded loops.** Each agent gets at most four model turns; the last has no tools.
- **No fallback answers.** Without an LLM key the API returns 503.

## Run it

Needs Python 3.11+, a [Gemini API key](https://aistudio.google.com), and a contact string for the SEC.

```bash
git clone https://github.com/saamiabdulsamad1234/FinSight-MCP && cd FinSight-MCP
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # fill in the values

uvicorn api.main:app          # starts the four MCP servers itself
streamlit run ui/app.py       # optional UI, in a second terminal
```

```bash
curl -X POST localhost:8000/query -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"query": "What were GS revenue and net income in its latest 10-K?"}'
```

| Endpoint | Purpose |
|---|---|
| `POST /query` | Ask a question (key required) |
| `GET /ready` | Pings each MCP server |
| `GET /metrics` | Query counts and measured p50/p95 latency (key required) |
| `GET /health` | Liveness |

Any MCP client can also use a server directly: `python -m mcp_servers.sec_filing_server` (stdio). Set `MCP_TRANSPORT=http` to run the servers separately over HTTP.

## Tests and evaluation

```bash
pip install -r requirements-dev.txt
pytest -q            # offline: scripted LLM, real MCP servers, fictional fixture company
python -m evals.run  # live: 9 questions, needs the keys above
```

The live evaluation reports tool recall and the share of answers whose figures are all grounded, and writes `evals/results.json`. **No live results are published yet**, so this README makes no accuracy or latency claims.

## Limitations

- Prices are daily closes, not real-time. Yahoo Finance is an unofficial source and can rate-limit.
- Only companies that file 10-Ks with us-gaap XBRL are covered; foreign filers (20-F) and funds return an error.
- Revenue uses the largest of several XBRL revenue tags. Banks report revenue inconsistently, so check it against the filing.
- `search_10k` is keyword search (BM25), so it misses passages that share no words with the query.
- VaR assumes the next day resembles the past year.

## Changes from v1

v1 returned random numbers for prices, ratios and risk, its agents did not call the MCP servers, and its README listed accuracy, latency and index-size figures that nothing in the repo supported. All of that has been removed.
