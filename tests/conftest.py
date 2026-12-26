from pathlib import Path

import pytest

from data import providers


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("FINSIGHT_FIXTURES", str(Path(__file__).parent / "fixtures"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("MCP_TRANSPORT", raising=False)
    for fn in (providers.price_history, providers._cik_map, providers.annual_financials, providers.latest_10k):
        fn.cache_clear()
