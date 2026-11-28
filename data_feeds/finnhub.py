"""
Finnhub adapters for fundamentals and company news.

Endpoints used (Finnhub REST v1, ``token`` query param):
  GET /stock/metric?symbol=&metric=all        (basic financials)
  GET /stock/profile2?symbol=                 (market cap, sector)
  GET /calendar/earnings?from=&to=&symbol=    (next earnings date)
  GET /company-news?symbol=&from=&to=

Metric field names follow Finnhub's ``metric`` dictionary; coverage varies by plan, so
every field is optional and the Fundamental agent degrades gracefully. Not exercised in
this repo's tests (no credentials).
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

import httpx

from config.settings import FinnhubCfg
from core.schemas import Fundamentals, NewsItem
from data_feeds.base import FundamentalsProvider, NewsProvider


class _FinnhubBase:
    def __init__(self, cfg: FinnhubCfg) -> None:
        self._client = httpx.AsyncClient(base_url=cfg.base_url, params={"token": cfg.api_key()},
                                         timeout=httpx.Timeout(15.0))

    async def _get(self, path: str, **params: Any) -> Any:
        resp = await self._client.get(path, params=params)
        resp.raise_for_status()
        return resp.json()

    async def aclose(self) -> None:
        await self._client.aclose()


def _pct(v: Any) -> float | None:
    """Finnhub reports growth rates in percent (12.3 == 12.3%)."""
    return None if v is None else float(v) / 100.0


class FinnhubFundamentals(_FinnhubBase, FundamentalsProvider):
    name = "finnhub"

    async def get_fundamentals(self, ticker: str) -> Fundamentals:
        metrics = (await self._get("/stock/metric", symbol=ticker, metric="all")).get("metric", {})
        profile = await self._get("/stock/profile2", symbol=ticker)
        today = datetime.now(timezone.utc).date()
        cal = await self._get("/calendar/earnings", symbol=ticker,
                              **{"from": today.isoformat(), "to": (today + timedelta(days=120)).isoformat()})
        upcoming = sorted(date.fromisoformat(e["date"]) for e in cal.get("earningsCalendar", []) if e.get("date"))
        mcap_musd = profile.get("marketCapitalization")
        market_cap = float(mcap_musd) * 1e6 if mcap_musd else None
        fcf_per_share = metrics.get("freeCashFlowPerShareTTM") or metrics.get("pfcfShareTTM")
        shares_m = profile.get("shareOutstanding")
        fcf = None
        if metrics.get("freeCashFlowPerShareTTM") and shares_m:
            fcf = float(fcf_per_share) * float(shares_m) * 1e6
        elif metrics.get("pfcfShareTTM") and market_cap:
            fcf = market_cap / float(metrics["pfcfShareTTM"])
        de = metrics.get("totalDebt/totalEquityQuarterly") or metrics.get("totalDebt/totalEquityAnnual")
        return Fundamentals(
            ticker=ticker,
            sector=profile.get("finnhubIndustry"),
            market_cap=market_cap,
            pe_ttm=metrics.get("peTTM") or metrics.get("peBasicExclExtraTTM"),
            forward_pe=metrics.get("forwardPE"),
            eps_growth_yoy=_pct(metrics.get("epsGrowthTTMYoy")),
            revenue_growth_yoy=_pct(metrics.get("revenueGrowthTTMYoy")),
            free_cash_flow=fcf,
            debt_to_equity=float(de) if de is not None else None,
            dividend_yield=(_pct(metrics.get("currentDividendYieldTTM")) or 0.0),
            next_earnings_date=upcoming[0] if upcoming else None,
        )


class FinnhubNews(_FinnhubBase, NewsProvider):
    name = "finnhub"

    async def get_news(self, ticker: str, since: datetime) -> list[NewsItem]:
        today = datetime.now(timezone.utc).date()
        rows = await self._get("/company-news", symbol=ticker,
                               **{"from": since.date().isoformat(), "to": today.isoformat()})
        items = []
        for r in rows or []:
            published = datetime.fromtimestamp(int(r["datetime"]), tz=timezone.utc)
            if published < since:
                continue
            items.append(
                NewsItem(id=str(r.get("id")), ticker=ticker, headline=r.get("headline", ""),
                         summary=r.get("summary", ""), source=str(r.get("source", "unknown")).lower(),
                         published_at=published, url=r.get("url"))
            )
        return items
