"""SEC_USER_AGENT handling: the configured identity is what EDGAR actually receives (offline)."""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest

from rag.edgar import DEFAULT_UA, EdgarClient, resolve_user_agent, user_agent_has_contact

TICKERS = {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}}
SUBMISSIONS = {"filings": {"recent": {
    "form": ["8-K"], "filingDate": ["2026-11-20"], "accessionNumber": ["0000320193-26-000099"],
    "primaryDocument": ["x.htm"], "items": ["4.02,9.01"], "primaryDocDescription": ["8-K"],
}}}


def recording_transport(seen: list[httpx.Request]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("company_tickers.json"):
            return httpx.Response(200, text=json.dumps(TICKERS))
        if "/submissions/" in request.url.path:
            return httpx.Response(200, text=json.dumps(SUBMISSIONS))
        return httpx.Response(200, text="<html><p>Item 4.02 Non-Reliance</p></html>")

    return httpx.MockTransport(handler)


@pytest.mark.parametrize("ua,ok", [
    ("Jane Smith jane.smith@example.com", True),
    ("Acme Research ops+sec@acme.co.uk", True),
    ("OptionsCommittee research bot (open-source project)", False),
    ("jane at example dot com", False),
    ("", False),
])
def test_contact_detection(ua: str, ok: bool) -> None:
    assert user_agent_has_contact(ua) is ok


def test_resolution_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    assert resolve_user_agent() == DEFAULT_UA
    monkeypatch.setenv("SEC_USER_AGENT", "  Env User env@example.com  ")
    assert resolve_user_agent() == "Env User env@example.com"  # trimmed
    assert resolve_user_agent("Explicit explicit@example.com") == "Explicit explicit@example.com"
    monkeypatch.setenv("SEC_USER_AGENT", "   ")
    assert resolve_user_agent() == DEFAULT_UA  # blank secret falls back rather than sending an empty header


def test_every_edgar_request_carries_the_configured_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEC_USER_AGENT", "Jane Smith jane.smith@example.com")
    seen: list[httpx.Request] = []

    async def go() -> None:
        async with EdgarClient(per_second=1000, transport=recording_transport(seen)) as edgar:
            filings = await edgar.filings("AAPL", forms=("8-K",))
            assert filings[0].items == ("4.02", "9.01")
            await edgar.fetch(filings[0])

    asyncio.run(go())
    assert len(seen) == 3  # ticker map, submissions, document
    assert {r.headers["user-agent"] for r in seen} == {"Jane Smith jane.smith@example.com"}
    assert {r.url.host for r in seen} == {"www.sec.gov", "data.sec.gov"}


def test_missing_contact_logs_a_warning(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with caplog.at_level(logging.WARNING, logger="rag.edgar"):
        client = EdgarClient(transport=recording_transport([]))
    assert client.user_agent == DEFAULT_UA and "SEC_USER_AGENT" in caplog.text
    asyncio.run(client.aclose())
    caplog.clear()
    monkeypatch.setenv("SEC_USER_AGENT", "Jane Smith jane.smith@example.com")
    with caplog.at_level(logging.WARNING, logger="rag.edgar"):
        asyncio.run(EdgarClient(transport=recording_transport([])).aclose())
    assert "SEC_USER_AGENT" not in caplog.text
