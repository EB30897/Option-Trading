"""Builds provider instances from config. Add new vendors here."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from config.settings import Settings
from core.schemas import Fundamentals, MacroEvent
from data_feeds.base import (
    FundamentalsProvider,
    MacroCalendarProvider,
    MarketDataProvider,
    NewsProvider,
    StaticMacroCalendar,
)


class CachedFundamentals(FundamentalsProvider):
    """
    Shares one in-flight request per ticker per cycle, so the Fundamental and Quant
    agents (which run concurrently) don't both hit the vendor. Call ``reset()`` at the
    start of each committee cycle.
    """

    def __init__(self, inner: FundamentalsProvider) -> None:
        self.inner = inner
        self.name = f"cached:{inner.name}"
        self._tasks: dict[str, asyncio.Task[Fundamentals]] = {}

    def reset(self) -> None:
        self._tasks.clear()

    async def get_fundamentals(self, ticker: str) -> Fundamentals:
        task = self._tasks.get(ticker)
        if task is None or (task.done() and task.exception() is not None):
            task = asyncio.ensure_future(self.inner.get_fundamentals(ticker))
            self._tasks[ticker] = task
        return await asyncio.shield(task)

    async def aclose(self) -> None:
        await self.inner.aclose()


@dataclass
class DataFeeds:
    market: MarketDataProvider
    fundamentals: CachedFundamentals
    news: NewsProvider
    macro: MacroCalendarProvider

    async def aclose(self) -> None:
        for p in (self.market, self.fundamentals, self.news):
            await p.aclose()


def build_feeds(settings: Settings) -> DataFeeds:
    p = settings.providers
    market: MarketDataProvider
    fundamentals: FundamentalsProvider
    news: NewsProvider

    if p.market_data == "tradier":
        from data_feeds.tradier import TradierMarketData

        market = TradierMarketData(p.tradier)
    else:
        from data_feeds.synthetic import SyntheticMarket

        market = SyntheticMarket(seed=p.synthetic_seed, risk_free_rate=settings.risk_free_rate)

    if p.fundamentals == "finnhub":
        from data_feeds.finnhub import FinnhubFundamentals

        fundamentals = FinnhubFundamentals(p.finnhub)
    else:
        from data_feeds.synthetic import SyntheticFundamentals

        fundamentals = SyntheticFundamentals(seed=p.synthetic_seed)

    if p.news == "finnhub":
        from data_feeds.finnhub import FinnhubNews

        news = FinnhubNews(p.finnhub)
    else:
        from data_feeds.synthetic import SyntheticNews

        news = SyntheticNews(seed=p.synthetic_seed)

    macro = StaticMacroCalendar([MacroEvent(**e.model_dump()) for e in settings.macro_calendar])
    return DataFeeds(market=market, fundamentals=CachedFundamentals(fundamentals), news=news, macro=macro)
