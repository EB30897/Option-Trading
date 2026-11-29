"""Tick-level exits through the Committee, using the synthetic option quote stream."""

from __future__ import annotations

import asyncio
from pathlib import Path

from config.settings import load_settings
from core.schemas import ExitRule, OrderStatus
from data_feeds.factory import build_feeds
from data_feeds.synthetic import SyntheticMarket
from main import Committee, build_broker, chain_quote_source
from storage.audit import AuditStore

CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"


def test_streamed_option_quote_matches_chain_snapshot() -> None:
    async def go() -> None:
        m = SyntheticMarket()
        exp = (await m.get_expirations("AAPL"))[4]
        chain = await m.get_option_chain("AAPL", exp)
        c = chain.contracts[len(chain.contracts) // 2]
        q = m.option_quote(c.symbol)
        assert q is not None and (q.bid, q.ask) == (c.bid, c.ask)

    asyncio.run(go())


def test_stream_quotes_trigger_tick_level_exit(tmp_path: Path) -> None:
    async def go() -> None:
        s = load_settings(CONFIG)
        s.storage.sqlite_path = tmp_path / "audit.db"
        s.execution.paper.fill_prob_at_mid = 1.0  # deterministic entry for the test
        s.risk.exits.confirm_ticks = 2
        feeds = build_feeds(s)
        quotes = chain_quote_source(feeds.market)
        c = Committee(s, feeds, build_broker(s, quotes), AuditStore(s.storage.sqlite_path), quotes)
        state = await c.run_cycle(submit=True, tickers=["MSFT", "JPM", "AAPL", "NVDA"])
        assert state.plan is not None
        filled = [p for p in c.broker.ledger.open_positions()]
        assert filled, "expected at least one filled entry"
        pos = filled[0]
        # Force a take-profit that is already reachable, then feed streamed quotes.
        # debit: value >= 0.01 always true; credit: cost-to-close <= 1e9 always true
        pos.take_profit = ExitRule(option_mark=1e9 if pos.entry_price < 0 else 0.01, description="test")
        pos.stop_loss = None
        assert set(c.stream_symbols()) >= {leg.occ_symbol for leg in pos.legs}
        n = 0
        async for q in feeds.market.stream_quotes(c.stream_symbols()):  # type: ignore[call-arg]
            if q.symbol.startswith(pos.ticker) and q.bid is not None:
                results = await c.on_quote(q)
                if results:
                    assert results[0].status in (OrderStatus.FILLED, OrderStatus.ACCEPTED)
                    break
            n += 1
            if n > 200:
                raise AssertionError("no exit triggered from streamed quotes")
        assert pos.status in ("closed", "closing")
        c.audit.close()
        await feeds.aclose()

    asyncio.run(go())


