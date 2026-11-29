"""
Point-in-time market for walk-forward backtests.

Wraps a fixed history of daily bars (and, if available, daily ATM IV) and answers
every ``MarketDataProvider`` call *as of* ``core.clock.now()``. Nothing after the
frozen date is visible to the agents. Option chains come from the parametric model in
``data_feeds.model_chain`` priced at that day's ATM IV, because historical chains are
a paid dataset. Plug a real chain archive in by subclassing and overriding
``get_option_chain``.

Where no IV history exists, ATM IV is modelled as ``HV20 x vrp`` (a variance-risk-premium
markup). That is an assumption, so reports label it ``iv_source = "hv_x_vrp"``.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import AsyncIterator
from datetime import date, timedelta

import numpy as np

from core import clock
from core.schemas import Bar, Fundamentals, OptionChain, Quote
from data_feeds.base import FundamentalsProvider, MarketDataProvider
from data_feeds.model_chain import ChainModel, model_chain


class HistoricalModelMarket(MarketDataProvider):
    name = "historical_model"

    def __init__(
        self,
        bars: dict[str, list[Bar]],
        iv: dict[str, list[float]] | None = None,
        risk_free_rate: float = 0.04,
        vrp: float = 1.1,
        chain_model: ChainModel = ChainModel(),
        seed: int = 7,
    ) -> None:
        self.bars = {k: sorted(v, key=lambda b: b.day) for k, v in bars.items()}
        self._days = {k: [b.day for b in v] for k, v in self.bars.items()}
        self.iv = iv or {}
        for k, series in self.iv.items():
            if len(series) != len(self.bars[k]):
                raise ValueError(f"IV series for {k} must align 1:1 with its bars")
        self.r = risk_free_rate
        self.vrp = vrp
        self.cm = chain_model
        self.seed = seed

    @property
    def iv_source(self) -> str:
        return "iv_history" if self.iv else "hv_x_vrp"

    def _idx(self, symbol: str) -> int:
        i = bisect.bisect_right(self._days[symbol], clock.today()) - 1
        if i < 0:
            raise LookupError(f"no {symbol} data on or before {clock.today()}")
        return i

    def trading_days(self, symbol: str) -> list[date]:
        return list(self._days[symbol])

    def atm_iv(self, symbol: str) -> float:
        i = self._idx(symbol)
        if symbol in self.iv:
            return float(self.iv[symbol][i])
        closes = np.array([b.close for b in self.bars[symbol][max(0, i - 20):i + 1]])
        if closes.size < 11:
            raise LookupError("not enough history to model IV")
        hv = float(np.std(np.diff(np.log(closes)), ddof=1) * math.sqrt(252))
        return max(hv * self.vrp, 0.05)

    async def get_quote(self, symbol: str) -> Quote:
        b = self.bars[symbol][self._idx(symbol)]
        return Quote(symbol=symbol, last=b.close, timestamp=clock.now())

    async def get_daily_bars(self, symbol: str, lookback_days: int) -> list[Bar]:
        i = self._idx(symbol)
        return self.bars[symbol][max(0, i + 1 - lookback_days):i + 1]

    async def get_atm_iv_history(self, symbol: str, lookback_days: int) -> list[float] | None:
        if symbol not in self.iv:
            return None
        i = self._idx(symbol)
        return [float(x) for x in self.iv[symbol][max(0, i + 1 - lookback_days):i + 1]]

    async def get_expirations(self, symbol: str) -> list[date]:
        today = clock.today()
        return [today + timedelta(days=k) for k in range(1, 76) if (today + timedelta(days=k)).weekday() == 4]

    async def get_option_chain(self, symbol: str, expiration: date) -> OptionChain:
        spot = (await self.get_quote(symbol)).last
        now = clock.now()
        contracts = model_chain(symbol, expiration, spot, now, self.r, self.atm_iv(symbol),
                                f"{self.seed}|{clock.today().isoformat()}", self.cm)
        return OptionChain(underlying=symbol, spot=spot, as_of=now, contracts=contracts)

    async def stream_quotes(self, symbols: list[str]) -> AsyncIterator[Quote]:
        raise NotImplementedError("historical market has no live stream")
        yield  # pragma: no cover

    # -- settlement (NOT point-in-time: only the backtester calls this) -----------------

    def settlement_price(self, symbol: str, expiration: date) -> float | None:
        """Close on expiry day (or the last session before it, e.g. a holiday)."""
        days = self._days[symbol]
        if not days or days[-1] < expiration:
            return None  # expiry is beyond the data: can't settle
        i = bisect.bisect_right(days, expiration) - 1
        return self.bars[symbol][i].close if i >= 0 else None


class StaticFundamentals(FundamentalsProvider):
    """Backtests have no point-in-time fundamentals; only dividend yield is used by Quant."""

    name = "static"

    def __init__(self, dividend_yield: float = 0.0) -> None:
        self.q = dividend_yield

    async def get_fundamentals(self, ticker: str) -> Fundamentals:
        return Fundamentals(ticker=ticker, dividend_yield=self.q)
