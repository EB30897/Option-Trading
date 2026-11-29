"""
SEC EDGAR client: ticker -> CIK, recent filings, primary documents, 8-K item codes.

Uses only the official free endpoints:
  https://www.sec.gov/files/company_tickers.json
  https://data.sec.gov/submissions/CIK##########.json
  https://www.sec.gov/Archives/edgar/data/<cik>/<accession>/<primaryDocument>

SEC fair-access policy: declare who you are in the User-Agent (name + contact email)
and stay under 10 requests/second. Set ``SEC_USER_AGENT="Your Name you@example.com"``.
Without it a generic tool name is sent, which SEC may throttle or block.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import httpx

from core import clock

DEFAULT_UA = "OptionsCommittee research bot (open-source project)"

# 8-K item codes (Form 8-K General Instructions) with a trading-risk severity.
ITEM_8K: dict[str, tuple[str, str]] = {
    "1.01": ("Entry into a material definitive agreement", "amber"),
    "1.02": ("Termination of a material definitive agreement", "amber"),
    "1.03": ("Bankruptcy or receivership", "red"),
    "1.04": ("Mine safety: shutdowns and patterns of violations", "info"),
    "1.05": ("Material cybersecurity incident", "red"),
    "2.01": ("Completion of acquisition or disposition of assets", "amber"),
    "2.02": ("Results of operations and financial condition", "info"),
    "2.03": ("Creation of a direct financial obligation", "info"),
    "2.04": ("Triggering events that accelerate a financial obligation", "red"),
    "2.05": ("Costs associated with exit or disposal activities", "amber"),
    "2.06": ("Material impairments", "amber"),
    "3.01": ("Notice of delisting or failure to satisfy a listing rule", "red"),
    "3.02": ("Unregistered sales of equity securities", "info"),
    "3.03": ("Material modification to rights of security holders", "amber"),
    "4.01": ("Changes in registrant's certifying accountant", "amber"),
    "4.02": ("Non-reliance on previously issued financial statements", "red"),
    "5.01": ("Changes in control of registrant", "amber"),
    "5.02": ("Departure/appointment of directors or certain officers", "amber"),
    "5.03": ("Amendments to articles of incorporation or bylaws", "info"),
    "5.07": ("Submission of matters to a vote of security holders", "info"),
    "7.01": ("Regulation FD disclosure", "info"),
    "8.01": ("Other events", "info"),
    "9.01": ("Financial statements and exhibits", "info"),
}


@dataclass(frozen=True)
class Filing:
    ticker: str
    cik: int
    form: str
    filed: date
    accession: str
    primary_document: str
    items: tuple[str, ...] = ()
    description: str = ""

    @property
    def url(self) -> str:
        return (f"https://www.sec.gov/Archives/edgar/data/{self.cik}/"
                f"{self.accession.replace('-', '')}/{self.primary_document}")

    @property
    def doc_id(self) -> str:
        return f"{self.ticker}:{self.form}:{self.accession}"


@dataclass
class _RateLimiter:
    per_second: float
    _last: float = field(default=0.0)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def wait(self) -> None:
        async with self._lock:
            gap = 1.0 / self.per_second - (time.monotonic() - self._last)
            if gap > 0:
                await asyncio.sleep(gap)
            self._last = time.monotonic()


_CONTACT = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
log = logging.getLogger("rag.edgar")


def user_agent_has_contact(ua: str) -> bool:
    """SEC fair-access policy asks for a contact email in the User-Agent."""
    return bool(_CONTACT.search(ua))


def resolve_user_agent(explicit: str | None = None) -> str:
    """Explicit argument > SEC_USER_AGENT env var > generic tool name."""
    return (explicit or os.environ.get("SEC_USER_AGENT", "").strip() or DEFAULT_UA)


class EdgarClient:
    def __init__(self, user_agent: str | None = None, per_second: float = 5.0, timeout: float = 60.0,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.user_agent = resolve_user_agent(user_agent)
        if not user_agent_has_contact(self.user_agent):
            log.warning("SEC User-Agent has no contact email; set SEC_USER_AGENT=\"Your Name you@example.com\" "
                        "(SEC may throttle or block undeclared tools)")
        self._c = httpx.AsyncClient(headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"},
                                    timeout=timeout, transport=transport)
        self._rl = _RateLimiter(per_second)
        self._ciks: dict[str, int] | None = None

    async def __aenter__(self) -> "EdgarClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._c.aclose()

    async def _get(self, url: str) -> httpx.Response:
        for attempt in range(4):
            await self._rl.wait()
            try:
                r = await self._c.get(url)
            except httpx.TransportError:
                await asyncio.sleep(2**attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                await asyncio.sleep(2**attempt)
                continue
            r.raise_for_status()
            return r
        raise RuntimeError(f"EDGAR request failed after retries: {url}")

    async def cik(self, ticker: str) -> int:
        if self._ciks is None:
            data: dict[str, Any] = (await self._get("https://www.sec.gov/files/company_tickers.json")).json()
            self._ciks = {str(v["ticker"]).upper(): int(v["cik_str"]) for v in data.values()}
        try:
            return self._ciks[ticker.upper().replace(".", "-")]
        except KeyError as exc:
            raise LookupError(f"{ticker} not found in SEC ticker map") from exc

    async def filings(self, ticker: str, forms: tuple[str, ...] = ("10-K", "10-Q", "8-K"),
                      limit_per_form: int = 4, since: date | None = None) -> list[Filing]:
        cik = await self.cik(ticker)
        sub = (await self._get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")).json()
        rec = sub["filings"]["recent"]
        out: list[Filing] = []
        counts: dict[str, int] = {}
        for i, form in enumerate(rec["form"]):
            if form not in forms or counts.get(form, 0) >= limit_per_form:
                continue
            filed = date.fromisoformat(rec["filingDate"][i])
            if since and filed < since:
                continue
            items = tuple(x.strip() for x in (rec.get("items", [""] * len(rec["form"]))[i] or "").split(",") if x.strip())
            out.append(Filing(ticker=ticker.upper(), cik=cik, form=form, filed=filed, accession=rec["accessionNumber"][i],
                              primary_document=rec["primaryDocument"][i], items=items,
                              description=rec.get("primaryDocDescription", [""] * len(rec["form"]))[i] or ""))
            counts[form] = counts.get(form, 0) + 1
        return out

    async def fetch(self, filing: Filing) -> str:
        return (await self._get(filing.url)).text


async def collect_8k_events(db: Any, edgar: EdgarClient, tickers: list[str], days: int = 365) -> dict[str, object]:
    """Store 8-K item codes as research events: (ticker, filed, '8-K', '<item> <description>')."""
    since = clock.today() - timedelta(days=days)
    out: dict[str, object] = {}
    for t in tickers:
        try:
            fs = await edgar.filings(t, forms=("8-K",), limit_per_form=200, since=since)
        except Exception as exc:  # noqa: BLE001
            out[t] = f"error: {exc!r}"
            continue
        rows = [(t, f.filed.isoformat(), "8-K", f"{it} {ITEM_8K.get(it, ('unknown', ''))[0]}") for f in fs for it in f.items]
        out[t] = db.upsert("events", rows)
    return out
