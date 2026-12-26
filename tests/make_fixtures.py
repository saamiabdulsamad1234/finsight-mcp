"""Regenerates tests/fixtures. The company and all values are fictional."""
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "fixtures"


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    market = rng.normal(0.0004, 0.009, 250)
    series = {"SPY": market, "ACME": 1.5 * market, "BETA": 0.5 * market + rng.normal(0, 0.008, 250)}
    for name, r in series.items():
        prices = 100 * np.concatenate([[1], np.cumprod(1 + r)])
        rows = [{"date": (date(2025, 1, 1) + timedelta(days=i)).isoformat(),
                 "close": round(float(p), 6), "volume": 1_000_000 + i} for i, p in enumerate(prices)]
        (OUT / f"prices_{name}.json").write_text(json.dumps(rows))

    def row(end, val, start=None, form="10-K", filed="2025-02-20", accn="0000000042-25-000001"):
        return {"end": end, "val": val, "form": form, "filed": filed, "accn": accn,
                **({"start": start} if start else {})}

    y = ("2024-12-31", "2024-01-01")
    facts = {
        "NetIncomeLoss": [row("2023-12-31", 90_000_000, "2023-01-01", filed="2024-02-20"),
                          row(y[0], 119_000_000, y[1]),
                          row(y[0], 120_000_000, y[1], form="10-K/A", filed="2025-04-01"),
                          row(y[0], 40_000_000, "2024-10-01"),
                          row("2025-03-31", 33_000_000, "2025-01-01", form="10-Q", filed="2025-05-01")],
        "Revenues": [row(y[0], 1_000_000_000, y[1])],
        "RevenueFromContractWithCustomerExcludingAssessedTax": [row(y[0], 700_000_000, y[1])],
        "Assets": [row(y[0], 2_400_000_000), row("2025-03-31", 2_500_000_000, form="10-Q")],
        "StockholdersEquity": [row(y[0], 800_000_000)],
    }
    (OUT / "facts_42.json").write_text(json.dumps(
        {"entityName": "Acme Test Corp (fictional)",
         "facts": {"us-gaap": {k: {"units": {"USD": v}} for k, v in facts.items()}}}, indent=1))
    (OUT / "company_tickers.json").write_text(json.dumps({"0": {"cik_str": 42, "ticker": "ACME", "title": "Acme"}}))
    (OUT / "submissions_42.json").write_text(json.dumps({"filings": {"recent": {
        "form": ["10-Q", "10-K"], "accessionNumber": ["0000000042-25-000002", "0000000042-25-000001"],
        "primaryDocument": ["q.htm", "acme-10k.htm"], "filingDate": ["2025-05-01", "2025-02-20"],
        "reportDate": ["2025-03-31", "2024-12-31"]}}}))
    filler = "The company makes test equipment for laboratories in several regions. " * 40
    (OUT / "10k_42.html").write_text(
        f"<html><style>x{{}}</style><body><p>{filler}</p><p>Item 1A. Risk Factors</p>"
        "<p>Our loans secured by commercial real estate expose us to credit losses if office "
        f"vacancies&nbsp;rise.</p><p>{filler}</p></body></html>")


if __name__ == "__main__":
    main()
