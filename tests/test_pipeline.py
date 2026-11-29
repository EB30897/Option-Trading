"""End-to-end: full committee cycle on synthetic data, paper fills, audit trail, exits."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

from config.settings import load_settings
from core.schemas import OrderStatus, Verdict
from data_feeds.factory import build_feeds
from main import Committee, build_broker, chain_quote_source
from storage.audit import AuditStore

CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"


def _committee(tmp_path: Path) -> Committee:
    s = load_settings(CONFIG)
    s.storage.sqlite_path = tmp_path / "audit.db"
    s.execution.paper.seed = 3
    feeds = build_feeds(s)
    quotes = chain_quote_source(feeds.market)
    return Committee(s, feeds, build_broker(s, quotes), AuditStore(s.storage.sqlite_path), quotes)


def test_full_cycle_paper(tmp_path: Path) -> None:
    async def go() -> None:
        c = _committee(tmp_path)
        state = await c.run_cycle(submit=True, tickers=["AAPL", "MSFT", "NVDA", "JPM"])
        plan = state.plan
        assert plan is not None and plan.mode == "paper"
        assert set(state.tickers) == {"AAPL", "MSFT", "NVDA", "JPM"}
        for ts in state.tickers.values():
            assert ts.quant is not None and ts.quant.meta.status.value != "error", ts.quant.meta.error
            for cand in ts.quant.candidates:
                for leg in cand.legs:  # liquidity filters hold for every leg we propose
                    assert leg.spread_pct <= c.settings.quant.liquidity.max_spread_pct
                    assert leg.open_interest >= c.settings.quant.liquidity.min_open_interest
        for e in plan.entries:
            assert e.risk.verdict is Verdict.APPROVED
            assert e.risk.capital_at_risk <= c.settings.risk.max_risk_per_trade_pct * state.account.equity + 1e-6
            assert e.order_result is not None
            assert e.order_result.status in (OrderStatus.FILLED, OrderStatus.ACCEPTED)
        assert len(plan.entries) <= c.settings.scoring.max_trades_per_day
        filled = [e for e in plan.entries if e.order_result and e.order_result.status is OrderStatus.FILLED]
        working = [e for e in plan.entries if e.order_result and e.order_result.status is OrderStatus.ACCEPTED]
        # Only confirmed fills become positions; working orders wait in the pending book.
        assert len(c.broker.ledger.data.positions) == len(filled)
        assert len(c.broker.ledger.data.pending) == len(working)

        # Audit trail is complete
        db = sqlite3.connect(c.settings.storage.sqlite_path)
        agents = {r[0] for r in db.execute("SELECT DISTINCT agent FROM agent_outputs")}
        assert {"fundamental_analyst", "news_sentiment", "options_quant", "chief_orchestrator"} <= agents
        assert db.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == len(plan.entries)

        # Monitor syncs working orders, marks positions and evaluates exits without error
        await c.monitor_positions()
        acct = await c.broker.get_account()
        assert len(acct.positions) <= len(plan.entries)
        assert all(p.entry_fees > 0 for p in c.broker.ledger.data.positions)  # commissions charged
        await c.feeds.aclose()
        c.audit.close()

    asyncio.run(go())


def test_agent_failure_is_isolated(tmp_path: Path) -> None:
    async def go() -> None:
        c = _committee(tmp_path)

        async def boom(ticker: str):  # noqa: ANN202
            raise ConnectionError("vendor down")

        c.feeds.fundamentals.inner.get_fundamentals = boom  # type: ignore[method-assign]
        state = await c.run_cycle(submit=False, tickers=["AAPL"])
        ts = state.tickers["AAPL"]
        assert ts.fundamental is not None and ts.fundamental.meta.status.value == "error"
        # The quant agent also depends on fundamentals (dividend yield) -> errors cleanly too,
        # and the plan simply has no trade rather than crashing.
        assert state.plan is not None and state.plan.entries == []
        c.audit.close()

    asyncio.run(go())
