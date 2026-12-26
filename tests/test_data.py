import numpy as np
import pytest

from agents.grounding import ungrounded_figures
from data import providers as p
from data.risk import aligned_returns, beta, historical_var, max_drawdown, sharpe
from data.search import search


def test_annual_figures_pick_full_year_and_latest_amendment():
    f = p.annual_financials("ACME")
    assert f["fiscal_year_end"] == "2024-12-31"
    assert f["values_usd"] == {"revenue": 1_000_000_000, "net_income": 120_000_000,
                               "total_assets": 2_400_000_000, "stockholders_equity": 800_000_000}


@pytest.mark.parametrize("bad", ["", "../etc", "A B", "TOOLONGTICKER"])
def test_bad_tickers_rejected(bad):
    with pytest.raises(p.DataUnavailable):
        p.price_history(bad)


def test_unknown_ticker_is_an_error_not_a_number():
    with pytest.raises(p.DataUnavailable):
        p.price_history("ZZZZ")


def test_sec_needs_contact(monkeypatch):
    monkeypatch.delenv("FINSIGHT_FIXTURES")
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(p.DataUnavailable, match="SEC_USER_AGENT"):
        p.annual_financials("ACME")


def test_filing_search_finds_the_risk_passage():
    filing = p.latest_10k("ACME")
    assert filing["url"].endswith("/42/000000004225000001/acme-10k.htm")
    top = search(filing["text"], "commercial real estate credit risk")[0]
    assert "office vacancies rise" in top["text"]
    assert search(filing["text"], "zebra") == []


def test_risk_maths_known_values():
    r = np.array([-0.05, -0.02, 0.0, 0.01, 0.03])
    assert historical_var(r, 0.75) == pytest.approx(0.02)
    assert historical_var(np.full(10, 0.01)) == 0
    assert sharpe(np.full(10, 0.01), 0.04) is None
    assert max_drawdown(np.array([0.1, -0.5, 0.2])) == pytest.approx(0.5)
    m = np.array([0.01, -0.02, 0.015, 0.003])
    assert beta(2 * m, m) == pytest.approx(2)


def test_returns_align_on_shared_dates():
    a = [{"date": f"d{i:03}", "close": 100 + i} for i in range(80)]
    dates, r = aligned_returns({"A": a, "B": a[5:]})
    assert len(dates) == 74 and r.shape == (74, 2)
    with pytest.raises(ValueError):
        aligned_returns({"A": a[:30], "B": a})


def test_grounding():
    src = ['{"net_income": 49552000000, "close_usd": 312.47, "var": 1.834}']
    assert ungrounded_figures("Net income was $49.6B, price $312.47, VaR 1.83%.", src) == []
    assert ungrounded_figures("Net income was $51.2B.", src) == ["$51.2B"]
    assert ungrounded_figures("Revenue was $1,234,567.", src) == ["$1,234,567"]
