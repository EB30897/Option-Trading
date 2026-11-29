"""
Stock-mode committee: the same Fundamental, News and Filings agents as options mode,
plus the stock strategy agent, a cash-account risk manager and a share paper broker.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
from pathlib import Path

from agents.fundamental import FundamentalAnalystAgent
from agents.sentiment import NewsSentimentAgent
from config.settings import Settings
from core import clock
from core.equity_schemas import EquityState, EquityTickerState
from core.schemas import AccountState, CommitteeState, OrderResult, OrderStatus, Quote
from data_feeds.factory import DataFeeds
from equity.agent import EquityStrategyAgent
from equity.broker import StockPaperBroker
from equity.chief import EquityChief
from equity.exits import exit_reason, ratchet
from equity.risk import EquityRiskManager
from storage.audit import AuditStore

log = logging.getLogger("equity")


def build_stock_broker(settings: Settings) -> StockPaperBroker:
    path = settings.storage.sqlite_path.parent / "stock_ledger.json"
    return StockPaperBroker(path, settings.stocks.starting_cash, settings.stocks.risk.commission_per_order)


class EquityCommittee:
    def __init__(self, settings: Settings, feeds: DataFeeds, broker: StockPaperBroker, audit: AuditStore) -> None:
        self.settings = settings
        self.feeds = feeds
        self.broker = broker
        self.audit = audit
        self.fundamental = FundamentalAnalystAgent(settings, feeds.fundamentals)
        self.sentiment = NewsSentimentAgent(settings, feeds.news, feeds.macro)
        self.strategy = EquityStrategyAgent(settings, feeds.market)
        self.risk = EquityRiskManager(settings)
        self.chief = EquityChief(settings, self.risk)
        self.filings = None
        self._edgar = None
        if settings.filings.enabled:
            from agents.filings import FilingsAgent
            from rag.edgar import EdgarClient

            self._edgar = EdgarClient()
            self.filings = FilingsAgent(settings, self._edgar)
        # The shared agents take the options blackboard; they only use it for context.
        self._ctx = CommitteeState(watchlist=settings.watchlist,
                                   account=AccountState(equity=1, start_of_day_equity=1, cash=1, buying_power=1))

    async def aclose(self) -> None:
        if self._edgar is not None:
            await self._edgar.aclose()

    async def _quote(self, ticker: str) -> Quote | None:
        try:
            return await self.feeds.market.get_quote(ticker)
        except Exception as exc:  # noqa: BLE001
            log.warning("quote %s failed: %r", ticker, exc)
            return None

    async def _refresh_marks(self) -> None:
        held = {p.ticker for p in self.broker.open_positions()}
        quotes = await asyncio.gather(*(self._quote(t) for t in held))
        self.broker.mark({q.symbol: q.last for q in quotes if q is not None})

    async def analyze(self, ticker: str, sem: asyncio.Semaphore) -> EquityTickerState:
        async with sem:
            fund, sent, eq, fil = await asyncio.gather(
                self.fundamental.run(self._ctx, ticker), self.sentiment.run(self._ctx, ticker),
                self.strategy.run(self._ctx, ticker),
                self.filings.run(self._ctx, ticker) if self.filings else asyncio.sleep(0, result=None))
        return EquityTickerState(ticker=ticker, fundamental=fund, sentiment=sent, equity=eq, filings=fil)

    async def run_cycle(self, submit: bool, tickers: list[str] | None = None) -> EquityState:
        self.feeds.fundamentals.reset()
        exits = await self.monitor_positions() if submit else []
        await self._refresh_marks()
        vix_q = await self._quote(self.settings.vix_symbol)
        watch = tickers or self.settings.watchlist
        state = EquityState(watchlist=watch, vix=vix_q.last if vix_q else None, account=self.broker.account(),
                            trades_today=self.broker.trades_today(), as_of_date=clock.today(), exits=exits)
        sem = asyncio.Semaphore(self.settings.runtime.max_parallel_tickers)
        states = await asyncio.gather(*(self.analyze(t, sem) for t in watch))
        state.tickers = {s.ticker: s for s in states}
        state.plan = self.chief.build_plan(state)
        if submit:
            await self._execute(state)
            state.account = self.broker.account()
        await self.audit.record_equity_run(state, self.settings)
        return state

    async def _execute(self, state: EquityState) -> None:
        assert state.plan is not None
        for e in state.plan.entries:
            if e.order is None:
                continue
            q = await self._quote(e.order.ticker)
            c = e.scored.candidate
            if q is None:
                res = OrderResult(client_order_id=e.order.client_order_id, broker=self.broker.name, broker_order_id=None,
                                  status=OrderStatus.REJECTED, paper=True, message="no quote")
            else:
                res = await self.broker.buy(e.order, q.ask or q.last, c.stop, c.target, c.signals.atr)
            e.order_result = res
            await self.audit.record_order(state.run_id, None, res)

    async def monitor_positions(self) -> list[OrderResult]:
        """Ratchet trailing stops and exit positions whose stop, target or time limit is hit."""
        out = []
        cfg = self.settings.stocks.risk
        for pos in self.broker.open_positions():
            q = await self._quote(pos.ticker)
            if q is None:
                continue
            ratchet(pos, q.last, cfg)
            reason = exit_reason(pos, q.last, clock.today(), cfg)
            if reason:
                res = await self.broker.sell(pos, q.bid or q.last, reason)
                await self.audit.record_order(None, None, res)
                log.info("EXIT %s: %s", pos.ticker, res.message)
                out.append(res)
        await self.broker.save()
        return out

    async def live(self, submit: bool, on_plan: object = None) -> None:
        cfg = self.settings.live
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, stop.set)

        async def evaluator() -> None:
            while not stop.is_set():
                state = await self.run_cycle(submit)
                if callable(on_plan):
                    on_plan(state)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=cfg.reevaluate_every_s)

        async def monitor() -> None:
            while not stop.is_set():
                if submit:
                    for res in await self.monitor_positions():
                        print(f"  EXIT {res.message}", flush=True)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=cfg.monitor_every_s)

        tasks = [asyncio.create_task(t()) for t in (evaluator, monitor)]
        await stop.wait()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def ledger_path(settings: Settings) -> Path:
    return settings.storage.sqlite_path.parent / "stock_ledger.json"
