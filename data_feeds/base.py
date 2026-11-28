"""
Provider-agnostic data interfaces.

Agents depend only on these ABCs. To add a vendor (Polygon, IBKR, Alpha Vantage,
NewsAPI, ...) implement the relevant class and register it in ``data_feeds.factory``.
"""

from __future__ import annotations

import abc
from collections.abc import AsyncIterator
from datetime import date, datetime

from core.schemas import Bar, Fundamentals, MacroEvent, NewsItem, OptionChain, Quote


class MarketDataProvider(abc.ABC):
    name: str = "abstract"

    @abc.abstractmethod
    async def get_quote(self, symbol: str) -> Quote: ...

    @abc.abstractmethod
    async def get_daily_bars(self, symbol: str, lookback_days: int) -> list[Bar]:
        """Daily OHLCV, oldest first, covering at least ``lookback_days`` sessions."""

    @abc.abstractmethod
    async def get_expirations(self, symbol: str) -> list[date]: ...

    @abc.abstractmethod
    async def get_option_chain(self, symbol: str, expiration: date) -> OptionChain: ...

    async def get_atm_iv_history(self, symbol: str, lookback_days: int) -> list[float] | None:
        """Vendor-supplied daily ATM IV history if available; ``None`` otherwise."""
        return None

    @abc.abstractmethod
    def stream_quotes(self, symbols: list[str]) -> AsyncIterator[Quote]:
        """Real-time quote stream (WebSocket where the vendor supports it)."""

    async def aclose(self) -> None:
        return None


class FundamentalsProvider(abc.ABC):
    name: str = "abstract"

    @abc.abstractmethod
    async def get_fundamentals(self, ticker: str) -> Fundamentals: ...

    async def aclose(self) -> None:
        return None


class NewsProvider(abc.ABC):
    name: str = "abstract"

    @abc.abstractmethod
    async def get_news(self, ticker: str, since: datetime) -> list[NewsItem]: ...

    async def aclose(self) -> None:
        return None


class MacroCalendarProvider(abc.ABC):
    @abc.abstractmethod
    async def get_events(self, start: datetime, end: datetime) -> list[MacroEvent]: ...


class StaticMacroCalendar(MacroCalendarProvider):
    """Macro events from config.yaml (FOMC/CPI dates are published a year ahead)."""

    def __init__(self, events: list[MacroEvent]) -> None:
        self._events = sorted(events, key=lambda e: e.scheduled_at)

    async def get_events(self, start: datetime, end: datetime) -> list[MacroEvent]:
        return [e for e in self._events if start <= e.scheduled_at <= end]
