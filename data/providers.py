"""Data access: Yahoo Finance prices and SEC EDGAR filings.

Nothing here invents a value. If a source is unreachable or lacks the data,
DataUnavailable is raised and the caller reports it.

Set FINSIGHT_FIXTURES to a directory to read recorded JSON instead of the
network. Tests use this; results then say source="fixture".
"""
import json
import os
import re
import time
from datetime import date
from functools import wraps
from html import unescape
from pathlib import Path

import httpx

TICKER = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,9}$")
TTL_SECONDS = 900


class DataUnavailable(Exception):
    pass


def clean_ticker(ticker: str) -> str:
    t = ticker.strip().upper()
    if not TICKER.match(t):
        raise DataUnavailable(f"'{ticker}' is not a valid ticker symbol")
    return t


def _cached(fn):
    store: dict = {}

    @wraps(fn)
    def wrapper(*args):
        hit = store.get(args)
        if hit and time.monotonic() - hit[0] < TTL_SECONDS:
            return hit[1]
        value = fn(*args)
        store[args] = (time.monotonic(), value)
        return value

    wrapper.cache_clear = store.clear
    return wrapper


def _fixture(name: str):
    root = os.getenv("FINSIGHT_FIXTURES")
    if not root:
        return None
    path = Path(root) / name
    if not path.exists():
        raise DataUnavailable(f"no fixture named {name}")
    return path.read_text()


def source_name(live: str) -> str:
    return "fixture" if os.getenv("FINSIGHT_FIXTURES") else live


# ---------------------------------------------------------------- prices

@_cached
def price_history(ticker: str, period: str = "1y") -> list[dict]:
    """Daily bars, oldest first: date, close (adjusted), volume."""
    ticker = clean_ticker(ticker)
    raw = _fixture(f"prices_{ticker}.json")
    if raw is not None:
        return json.loads(raw)

    import yfinance as yf

    try:
        frame = yf.Ticker(ticker).history(period=period, auto_adjust=True)
    except Exception as exc:
        raise DataUnavailable(f"price lookup failed for {ticker}: {type(exc).__name__}") from exc
    frame = frame.dropna(subset=["Close"]) if len(frame) else frame
    if len(frame) == 0:
        raise DataUnavailable(f"no price data for {ticker}")
    return [
        {"date": d.strftime("%Y-%m-%d"), "close": float(r["Close"]), "volume": int(r["Volume"])}
        for d, r in frame.iterrows()
    ]


# ----------------------------------------------------------------- EDGAR

def _sec_get(url: str) -> str:
    agent = os.getenv("SEC_USER_AGENT", "")
    if "@" not in agent:
        raise DataUnavailable("set SEC_USER_AGENT to 'Your Name you@example.com' (SEC requires it)")
    try:
        r = httpx.get(url, headers={"User-Agent": agent}, timeout=30, follow_redirects=True)
        r.raise_for_status()
    except httpx.HTTPError as exc:
        raise DataUnavailable(f"SEC request failed: {type(exc).__name__}") from exc
    return r.text


@_cached
def _cik_map() -> dict[str, int]:
    raw = _fixture("company_tickers.json") or _sec_get("https://www.sec.gov/files/company_tickers.json")
    return {row["ticker"].upper(): int(row["cik_str"]) for row in json.loads(raw).values()}


def cik_for(ticker: str) -> int:
    ticker = clean_ticker(ticker)
    try:
        return _cik_map()[ticker.replace(".", "-")]
    except KeyError:
        raise DataUnavailable(f"{ticker} is not in SEC's ticker list") from None


FLOW_TAGS = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "RevenuesNetOfInterestExpense",
        "SalesRevenueNet",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
}
INSTANT_TAGS = {
    "total_assets": ["Assets"],
    "stockholders_equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
}


def _annual(facts: dict, tag: str, flow: bool) -> dict[str, dict]:
    """10-K values for one XBRL tag, keyed by period end; latest filing wins."""
    out: dict[str, dict] = {}
    for row in facts.get(tag, {}).get("units", {}).get("USD", []):
        if row.get("form") not in ("10-K", "10-K/A"):
            continue
        if flow:
            if "start" not in row:
                continue
            days = (date.fromisoformat(row["end"]) - date.fromisoformat(row["start"])).days
            if not 350 <= days <= 380:  # skip quarterly rows repeated in the 10-K
                continue
        kept = out.get(row["end"])
        if kept is None or row["filed"] > kept["filed"]:
            out[row["end"]] = row
    return out


def _largest(facts: dict, tags: list[str], end: str, flow: bool):
    """Value for the first tag that reports this period.

    Revenue is the exception: companies can report both a total and a
    sub-total under different tags, so the largest one is the total.
    """
    rows = [(t, _annual(facts, t, flow).get(end)) for t in tags]
    rows = [(t, r) for t, r in rows if r]
    if not rows:
        return None
    if tags is FLOW_TAGS["revenue"]:
        return max(rows, key=lambda x: x[1]["val"])
    return rows[0]


@_cached
def annual_financials(ticker: str) -> dict:
    """Latest fiscal year from the company's 10-K XBRL facts.

    Every figure is from the same period end; missing ones are None.
    """
    cik = cik_for(ticker)
    raw = _fixture(f"facts_{cik}.json") or _sec_get(
        f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
    )
    body = json.loads(raw)
    facts = body.get("facts", {}).get("us-gaap", {})
    ends = [e for t in FLOW_TAGS["net_income"] for e in _annual(facts, t, True)]
    if not ends:
        raise DataUnavailable(f"no annual us-gaap 10-K data for {ticker.upper()} (foreign filer or fund?)")
    end = max(ends)

    values, tags, accession = {}, {}, None
    for group, flow in ((FLOW_TAGS, True), (INSTANT_TAGS, False)):
        for name, candidates in group.items():
            found = _largest(facts, candidates, end, flow)
            values[name] = found[1]["val"] if found else None
            tags[name] = found[0] if found else None
            if name == "net_income" and found:
                accession = found[1]["accn"]
    return {
        "ticker": ticker.upper(),
        "company": body.get("entityName"),
        "cik": cik,
        "fiscal_year_end": end,
        "accession": accession,
        "values_usd": values,
        "xbrl_tags": tags,
        "source": source_name("SEC EDGAR companyfacts"),
    }


def _strip_html(html: str) -> str:
    html = re.sub(r"(?is)<(script|style|ix:header)\b.*?</\1>", " ", html)
    html = re.sub(r"(?i)</(p|div|tr|li|h[1-6])>|<br\s*/?>", "\n", html)
    text = unescape(re.sub(r"<[^>]+>", " ", html))
    text = re.sub(r"[ \t\xa0]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


@_cached
def latest_10k(ticker: str) -> dict:
    """Text and URL of the most recent 10-K."""
    cik = cik_for(ticker)
    raw = _fixture(f"submissions_{cik}.json") or _sec_get(
        f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
    )
    recent = json.loads(raw)["filings"]["recent"]
    for i in range(len(recent["form"])):
        if recent["form"][i] == "10-K":
            break
    else:
        raise DataUnavailable(f"no recent 10-K for {ticker.upper()}")
    accession, doc = recent["accessionNumber"][i], recent["primaryDocument"][i]
    url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{doc}"
    html = _fixture(f"10k_{cik}.html") or _sec_get(url)
    return {
        "url": url,
        "accession": accession,
        "filed": recent["filingDate"][i],
        "period": recent["reportDate"][i],
        "text": _strip_html(html),
    }
