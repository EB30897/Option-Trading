"""
Deterministic synthetic market so the full pipeline runs offline, in tests, and in CI.

THIS IS NOT MARKET DATA. Prices, chains, fundamentals and headlines are generated from
a seeded random process (stable per ticker per calendar day). Use it to exercise the
system end to end; switch ``providers.*`` in config.yaml to real adapters to trade.
"""

from __future__ import annotations

import asyncio
import math
import zlib
from collections.abc import AsyncIterator
from datetime import date, datetime, time, timedelta, timezone

import numpy as np

from core.schemas import (
    Bar,
    Fundamentals,
    NewsItem,
    OptionChain,
    OptionContract,
    OptionKind,
    Quote,
)
from data_feeds.base import FundamentalsProvider, MarketDataProvider, NewsProvider
from quant.options_math import CALENDAR_DAYS, bsm_price, rolling_historical_volatility

# Rough, illustrative starting levels and vol regimes - not live prices.
_PROFILES: dict[str, tuple[float, float]] = {
    "AAPL": (230.0, 0.24), "MSFT": (480.0, 0.22), "NVDA": (180.0, 0.45),
    "AMZN": (225.0, 0.30), "GOOGL": (250.0, 0.28), "META": (690.0, 0.34),
    "AVGO": (340.0, 0.40), "TSLA": (420.0, 0.55), "JPM": (300.0, 0.22),
    "LLY": (900.0, 0.30), "VIX": (16.5, 0.80),
}

_POSITIVE = [
    "{t} beats estimates as cloud revenue accelerates",
    "Analyst upgrades {t} to Buy, raises price target",
    "{t} unveils new AI product line to strong early demand",
    "{t} announces $20B buyback and dividend increase",
    "{t} raises full-year guidance on robust demand",
]
_NEGATIVE = [
    "{t} faces antitrust lawsuit from DOJ",
    "Analyst downgrades {t} to Sell citing slowing growth",
    "{t} cuts guidance amid weaker consumer spending",
    "{t} recalls flagship product over safety concerns",
    "Regulators open probe into {t} accounting practices",
]
_NEUTRAL = [
    "{t} to present at upcoming investor conference",
    "{t} files 10-Q with the SEC",
    "{t} names new head of investor relations",
]


def _rng(*parts: object) -> np.random.Generator:
    key = "|".join(str(p) for p in parts).encode()
    return np.random.default_rng(zlib.crc32(key))


def _profile(ticker: str, seed: int) -> tuple[float, float]:
    if ticker in _PROFILES:
        return _PROFILES[ticker]
    r = _rng(seed, ticker, "profile")
    return float(r.uniform(50, 500)), float(r.uniform(0.2, 0.5))


class SyntheticMarket(MarketDataProvider):
    name = "synthetic"

    def __init__(self, seed: int = 7, risk_free_rate: float = 0.04, history_days: int = 400) -> None:
        self.seed = seed
        self.r = risk_free_rate
        self.history_days = history_days
        self._today = datetime.now(timezone.utc).date()
        self._cache: dict[str, tuple[list[Bar], np.ndarray]] = {}
        self._live_spot: dict[str, float] = {}

    # -- history -----------------------------------------------------------------------

    def _history(self, symbol: str) -> tuple[list[Bar], np.ndarray]:
        if symbol in self._cache:
            return self._cache[symbol]
        start_px, vol = _profile(symbol, self.seed)
        r = _rng(self.seed, symbol, self._today.isoformat(), "hist")
        n = self.history_days
        # Regime-switching vol so HV / IV rank vary realistically through the sample
        regime = np.clip(vol * np.exp(np.cumsum(r.normal(0, 0.06, n))), vol * 0.5, vol * 2.0)
        drift = 0.08 / 252
        rets = drift - 0.5 * (regime**2) / 252 + regime / math.sqrt(252) * r.standard_t(6, n) / math.sqrt(1.5)
        path = np.exp(np.cumsum(rets))
        closes = start_px * path / path[-1]  # anchor today's close at the profile level
        days: list[date] = []
        d = self._today
        while len(days) < n:
            d -= timedelta(days=1)
            if d.weekday() < 5:
                days.append(d)
        days.reverse()
        bars = []
        for day, c, sig in zip(days, closes, regime):
            rng_hl = c * sig / math.sqrt(252)
            o = c * (1 + r.normal(0, sig / math.sqrt(252) / 3))
            bars.append(
                Bar(day=day, open=round(o, 2), high=round(max(o, c) + abs(r.normal(0, rng_hl / 2)), 2),
                    low=round(min(o, c) - abs(r.normal(0, rng_hl / 2)), 2), close=round(c, 2),
                    volume=int(r.uniform(5e6, 6e7)))
            )
        # Implied vol tracks realised vol with a variance risk premium + noise
        hv = rolling_historical_volatility(closes, 20)
        hv = np.concatenate([np.full(n - 1 - hv.size, hv[0]), hv])
        iv_hist = np.clip(hv * r.uniform(1.0, 1.2) + r.normal(0, 0.015, hv.size), 0.08, 2.5)
        self._cache[symbol] = (bars, iv_hist)
        return bars, iv_hist

    def _spot(self, symbol: str) -> float:
        return self._live_spot.get(symbol) or self._history(symbol)[0][-1].close

    # -- MarketDataProvider -------------------------------------------------------------

    async def get_quote(self, symbol: str) -> Quote:
        if symbol == "VIX":  # index level, mean-reverting around its profile - not a GBM
            r = _rng(self.seed, symbol, self._today.isoformat(), "vix")
            s = round(float(_PROFILES["VIX"][0] * np.exp(r.normal(0, 0.12))), 2)
            return Quote(symbol=symbol, last=s)
        s = self._spot(symbol)
        return Quote(symbol=symbol, last=s, bid=round(s - 0.01, 2), ask=round(s + 0.01, 2))

    async def get_daily_bars(self, symbol: str, lookback_days: int) -> list[Bar]:
        return self._history(symbol)[0][-lookback_days:]

    async def get_atm_iv_history(self, symbol: str, lookback_days: int) -> list[float] | None:
        return [float(x) for x in self._history(symbol)[1][-lookback_days:]]

    async def get_expirations(self, symbol: str) -> list[date]:
        out, d = [], self._today
        while d <= self._today + timedelta(days=75):
            d += timedelta(days=1)
            if d.weekday() == 4:
                out.append(d)
        return out

    async def get_option_chain(self, symbol: str, expiration: date) -> OptionChain:
        spot = self._spot(symbol)
        _, iv_hist = self._history(symbol)
        atm_iv = float(iv_hist[-1])
        now = datetime.now(timezone.utc)
        expiry_dt = datetime.combine(expiration, time(20, 0), tzinfo=timezone.utc)
        T = max((expiry_dt - now).total_seconds() / 86400 / CALENDAR_DAYS, 1 / CALENDAR_DAYS)
        r = _rng(self.seed, symbol, expiration.isoformat(), self._today.isoformat(), "chain")
        step = _strike_step(spot)
        center = round(spot / step) * step
        strikes = [center + i * step for i in range(-25, 26) if center + i * step > 0]
        term = 1.0 + 0.08 * math.log(max(T * 12, 0.25))  # mild upward term structure
        contracts: list[OptionContract] = []
        for k in strikes:
            m = math.log(k / spot)
            iv = max(atm_iv * term * (1 - 0.9 * m + 2.5 * m * m), 0.05)
            for kind in (OptionKind.CALL, OptionKind.PUT):
                fair = float(bsm_price(spot, k, T, self.r, iv, "call" if kind is OptionKind.CALL else "put"))
                moneyness = abs(m) / max(atm_iv * math.sqrt(T), 1e-3)
                spread_pct = 0.012 + 0.012 * moneyness + float(r.uniform(0, 0.02))
                if r.random() < 0.08:  # sprinkle illiquid quotes to exercise the filters
                    spread_pct *= 4
                half = max(0.01, fair * spread_pct / 2)
                bid = max(round(fair - half, 2), 0.0)
                ask = round(fair + half, 2)
                if ask <= 0.01:
                    continue
                oi = int(max(0, r.lognormal(8.0 - 0.9 * moneyness, 0.8)))
                vol = int(max(0, oi * r.uniform(0.05, 0.6)))
                contracts.append(
                    OptionContract(
                        symbol=_occ(symbol, expiration, kind, k), underlying=symbol, kind=kind,
                        strike=round(k, 2), expiration=expiration, bid=bid, ask=ask,
                        last=round(fair, 2), volume=vol, open_interest=oi, vendor_iv=round(iv, 4),
                    )
                )
        return OptionChain(underlying=symbol, spot=spot, as_of=now, contracts=contracts)

    async def stream_quotes(self, symbols: list[str], interval_s: float = 1.0) -> AsyncIterator[Quote]:
        r = np.random.default_rng()
        while True:
            for s in symbols:
                _, vol = _profile(s, self.seed)
                px = self._spot(s) * math.exp(r.normal(0, vol / math.sqrt(252 * 390 * 60)))
                self._live_spot[s] = round(px, 2)
                yield Quote(symbol=s, last=self._live_spot[s])
            await asyncio.sleep(interval_s)


class SyntheticFundamentals(FundamentalsProvider):
    name = "synthetic"

    def __init__(self, seed: int = 7) -> None:
        self.seed = seed

    async def get_fundamentals(self, ticker: str) -> Fundamentals:
        r = _rng(self.seed, ticker, "fund")
        px, _ = _profile(ticker, self.seed)
        mcap = float(r.uniform(3e11, 4e12))
        today = datetime.now(timezone.utc).date()
        return Fundamentals(
            ticker=ticker,
            sector="Technology",
            market_cap=mcap,
            pe_ttm=float(r.uniform(15, 60)),
            forward_pe=float(r.uniform(12, 45)),
            eps_growth_yoy=float(r.normal(0.12, 0.12)),
            revenue_growth_yoy=float(r.normal(0.09, 0.08)),
            free_cash_flow=mcap * float(r.uniform(0.005, 0.05)),
            debt_to_equity=float(r.uniform(0.1, 2.0)),
            dividend_yield=float(r.choice([0.0, 0.005, 0.01, 0.02])),
            next_earnings_date=today + timedelta(days=int(r.integers(5, 90))),
        )


class SyntheticNews(NewsProvider):
    name = "synthetic"

    def __init__(self, seed: int = 7) -> None:
        self.seed = seed

    async def get_news(self, ticker: str, since: datetime) -> list[NewsItem]:
        now = datetime.now(timezone.utc)
        r = _rng(self.seed, ticker, now.date().isoformat(), "news")
        tone = r.normal(0, 1)  # per-ticker narrative
        items: list[NewsItem] = []
        for i in range(int(r.integers(2, 7))):
            u = r.random()
            pool = _POSITIVE if u < 0.5 + 0.2 * tone else _NEGATIVE
            if r.random() < 0.25:
                pool = _NEUTRAL
            hours_ago = float(r.exponential(14))
            published = now - timedelta(hours=hours_ago)
            if published < since:
                continue
            items.append(
                NewsItem(
                    id=f"syn-{ticker}-{i}-{now.date().isoformat()}",
                    ticker=ticker,
                    headline=pool[int(r.integers(0, len(pool)))].format(t=ticker),
                    source=str(r.choice(["reuters", "bloomberg", "benzinga", "seekingalpha", "sec"])),
                    published_at=published,
                )
            )
        return items


def _strike_step(spot: float) -> float:
    if spot < 25:
        return 0.5
    if spot < 100:
        return 1.0
    if spot < 250:
        return 2.5
    if spot < 500:
        return 5.0
    return 10.0


def _occ(root: str, expiration: date, kind: OptionKind, strike: float) -> str:
    return f"{root}{expiration:%y%m%d}{'C' if kind is OptionKind.CALL else 'P'}{int(round(strike * 1000)):08d}"
