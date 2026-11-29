"""
Live integration tests against the free public sources (FRED, SEC EDGAR).

Skipped unless RUN_NETWORK_TESTS=1, because they depend on the network and on third
parties. They exist to catch upstream changes: a new CSV format, renamed JSON fields, a
User-Agent policy change (FRED once started dropping some custom User-Agents).

    RUN_NETWORK_TESTS=1 python -m pytest -m network
"""

from __future__ import annotations

import asyncio
import os
from datetime import date, timedelta

import pytest

from rag.chunking import chunk_document
from rag.edgar import EdgarClient
from research.public_data import fetch_fred

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(os.environ.get("RUN_NETWORK_TESTS") != "1", reason="set RUN_NETWORK_TESTS=1 to run"),
]


def test_fred_series_are_current() -> None:
    data = fetch_fred(("VIXCLS", "SP500"))
    for sid, rows in data.items():
        assert len(rows) > 1000, sid
        last = date.fromisoformat(rows[-1][0])
        assert last > date.today() - timedelta(days=14), f"{sid} stale: last {last}"
        assert all(v > 0 for _, v in rows[-50:])


def test_edgar_filings_and_structure() -> None:
    async def go() -> None:
        async with EdgarClient() as edgar:
            filings = await edgar.filings("AAPL", forms=("10-K", "8-K"), limit_per_form=1)
            forms = {f.form for f in filings}
            assert {"10-K", "8-K"} <= forms
            tenk = next(f for f in filings if f.form == "10-K")
            chunks = chunk_document(await edgar.fetch(tenk), "AAPL 10-K", form="10-K")
            sections = {c.section for c in chunks}
            assert any("Item 1A" in s for s in sections), "10-K Item structure no longer detected"
            assert len(chunks) > 50

    asyncio.run(go())


@pytest.mark.skipif(os.environ.get("REQUIRE_SEC_USER_AGENT") != "1",
                    reason="set REQUIRE_SEC_USER_AGENT=1 to require a configured SEC identity (CI live job does)")
def test_sec_user_agent_secret_is_configured_and_accepted() -> None:
    from rag.edgar import user_agent_has_contact

    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    assert ua, ("SEC_USER_AGENT is not set. In CI add a repository secret: Settings > Secrets and variables > "
                "Actions > New repository secret, name SEC_USER_AGENT, value 'Your Name you@example.com'")
    assert user_agent_has_contact(ua), "SEC_USER_AGENT has no contact email; SEC asks for 'Name email@domain'"

    async def go() -> None:
        async with EdgarClient() as edgar:
            assert edgar.user_agent == ua
            assert await edgar.cik("AAPL") == 320193  # SEC accepted this identity

    asyncio.run(go())
