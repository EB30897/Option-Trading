"""
Daily collector: snapshot each ticker's volatility surface, bars, headlines and events
into the research DB. Schedule it once per trading day after the close, e.g.

    35 21 * * 1-5  cd /path/to/repo && python -m research collect --market --public --edgar

Per ticker and expiry (7-120 DTE) it records the fitted-smile ATM IV, the 25-delta
put and call IVs, risk reversal (call25 - put25) and butterfly. It also records a
30-day constant-maturity ATM IV (interpolated in total variance), which is the series
the single-name studies use. With the synthetic provider the data is synthetic: point
``providers.market_data`` at a real feed to build a real dataset.
"""

from __future__ import annotations

import asyncio
import logging
import math
from datetime import date, datetime, timedelta

from agents.lexicon import classify_catalyst, lexicon_polarity
from agents.quant_agent import year_fraction
from config.settings import LiquidityCfg, Settings
from core import clock
from core.schemas import OptionChain
from data_feeds.factory import DataFeeds
from quant.options_math import bsm_greeks
from quant.smile import SmileFit, fit_smile
from quant.strategies import price_chain
from research.db import ResearchDB

log = logging.getLogger("research.collect")

_LOOSE = LiquidityCfg(max_spread_pct=0.25, min_open_interest=0, min_volume=0)


def delta_strike(smile: SmileFit, spot: float, T: float, r: float, q: float, kind: str, target: float) -> float:
    """Strike whose BSM delta (at that strike's smile vol) equals ``target`` (bisection)."""
    lo, hi = spot * math.exp(-4 * smile.atm_vol * math.sqrt(T)), spot * math.exp(4 * smile.atm_vol * math.sqrt(T))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        d = bsm_greeks(spot, mid, T, r, float(smile.iv(mid)), kind, q).delta  # type: ignore[arg-type]
        # call delta falls as strike rises; put delta (negative) also falls toward -1 as strike rises
        if d > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def surface_rows(ticker: str, day: date, spot: float, chains_by_exp: dict[date, OptionChain], r: float, q: float,
                 now_dt: datetime) -> list[tuple[object, ...]]:
    rows: list[tuple[object, ...]] = []
    term: list[tuple[float, float]] = []  # (T, atm_iv)
    for exp, chain in sorted(chains_by_exp.items()):
        T = year_fraction(exp, now_dt)
        priced, _ = price_chain(chain, T, r, q, _LOOSE)
        smile = fit_smile(priced, spot, T, r, q)
        if smile is None:
            continue
        atm = smile.atm_vol
        k_put = delta_strike(smile, spot, T, r, q, "put", -0.25)
        k_call = delta_strike(smile, spot, T, r, q, "call", 0.25)
        p25, c25 = float(smile.iv(k_put)), float(smile.iv(k_call))
        rows.append((ticker, day.isoformat(), exp.isoformat(), (exp - day).days, atm, p25, c25, c25 - p25,
                     0.5 * (p25 + c25) - atm, spot, len(priced)))
        term.append((T, atm))
    cm = constant_maturity_iv(term, 30 / 365)
    if cm is not None:
        rows.append((ticker, day.isoformat(), "", 30, cm, None, None, None, None, spot, None))
    return rows


def constant_maturity_iv(term: list[tuple[float, float]], target_T: float) -> float | None:
    """Linear interpolation in total variance (sigma^2 T); flat extrapolation within 2x range."""
    if not term:
        return None
    term = sorted(term)
    if target_T <= term[0][0]:
        return term[0][1] if term[0][0] <= 2 * target_T else None
    if target_T >= term[-1][0]:
        return term[-1][1] if term[-1][0] >= target_T / 2 else None
    for (t0, v0), (t1, v1) in zip(term, term[1:]):
        if t0 <= target_T <= t1:
            w0, w1 = v0**2 * t0, v1**2 * t1
            w = w0 + (w1 - w0) * (target_T - t0) / (t1 - t0)
            return math.sqrt(max(w, 0.0) / target_T)
    return None


async def collect_ticker(db: ResearchDB, feeds: DataFeeds, settings: Settings, ticker: str) -> dict[str, int]:
    now = clock.now()
    day = now.date()
    r = settings.risk_free_rate
    m = feeds.market
    bars, quote, exps, fund = await asyncio.gather(
        m.get_daily_bars(ticker, 30), m.get_quote(ticker), m.get_expirations(ticker),
        feeds.fundamentals.get_fundamentals(ticker))
    n_bars = db.upsert("bars", [(ticker, b.day.isoformat(), b.open, b.high, b.low, b.close, b.volume) for b in bars])
    want = [e for e in exps if 7 <= (e - day).days <= 120]
    chains = await asyncio.gather(*(m.get_option_chain(ticker, e) for e in want), return_exceptions=True)
    by_exp: dict[date, OptionChain] = {e: c for e, c in zip(want, chains) if isinstance(c, OptionChain)}
    n_surf = db.upsert("surface", surface_rows(ticker, day, quote.last, by_exp, r, fund.dividend_yield, now))

    news = await feeds.news.get_news(ticker, since=now - timedelta(days=2))
    rows = []
    for it in news:
        text = f"{it.headline}. {it.summary}"
        cat, impact = classify_catalyst(text)
        rows.append((it.id, ticker, it.published_at.isoformat(), it.published_at.date().isoformat(), it.headline,
                     it.source, lexicon_polarity(text), cat.value, impact))
    n_news = db.upsert("headlines", rows)
    n_ev = db.upsert("events", [(ticker, fund.next_earnings_date.isoformat(), "earnings", "")]) \
        if fund.next_earnings_date else 0
    return {"bars": n_bars, "surface": n_surf, "headlines": n_news, "events": n_ev}


async def collect_market(db: ResearchDB, feeds: DataFeeds, settings: Settings, tickers: list[str]) -> dict[str, object]:
    if settings.providers.market_data == "synthetic":
        log.warning("market_data provider is SYNTHETIC: the collected surface data is not real")
    feeds.fundamentals.reset()
    sem = asyncio.Semaphore(settings.runtime.max_parallel_tickers)

    async def one(t: str) -> tuple[str, object]:
        async with sem:
            try:
                return t, await collect_ticker(db, feeds, settings, t)
            except Exception as exc:  # noqa: BLE001 - one ticker failing must not stop the run
                log.warning("collect %s failed: %r", t, exc)
                return t, f"error: {exc!r}"

    return dict(await asyncio.gather(*(one(t) for t in tickers)))
