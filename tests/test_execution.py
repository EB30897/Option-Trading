from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from config.settings import ExitCfg, PaperFillCfg
from core import clock
from core.schemas import (
    ExitRule,
    GreeksSnapshot,
    LegSpec,
    OptionKind,
    OrderLeg,
    OrderRequest,
    OrderResult,
    OrderStatus,
    Position,
    Quote,
    StrategyType,
)
from execution.base import Broker, OrderUpdate, PendingOrder, PositionLedger
from execution.exit_monitor import ExitMonitor, exit_reason
from execution.paper import PaperBroker
from execution.pricing import LegQuote, order_prices, position_prices

A, B = "XYZ270115C00100000", "XYZ270115C00110000"
NOW = datetime(2026, 12, 1, 15, tzinfo=timezone.utc)


class Book:
    """Mutable quote source for tests."""

    def __init__(self) -> None:
        self.q = {A: LegQuote(2.9, 3.1), B: LegQuote(0.9, 1.1)}  # spread: mid 2.0, natural 2.2

    async def __call__(self, symbols: list[str]) -> dict[str, LegQuote]:
        return {s: self.q[s] for s in symbols if s in self.q}


def _leg(sym: str, side: str, strike: float) -> LegSpec:
    return LegSpec(occ_symbol=sym, kind=OptionKind.CALL, strike=strike, side=side, bid=0, ask=0, mid=0,  # type: ignore[arg-type]
                   fill_price=0, iv=0.3, open_interest=1000, volume=100, spread_pct=0.02)


def position(contracts: int = 2, stop: float = 1.0, target: float = 3.5, guard: float | None = None) -> Position:
    return Position(candidate_id="c1", ticker="XYZ", strategy=StrategyType.BULL_CALL_DEBIT,
                    legs=[_leg(A, "buy", 100), _leg(B, "sell", 110)], contracts=contracts, entry_price=2.1,
                    greeks_per_unit=GreeksSnapshot(delta=40, gamma=1, theta_usd_per_day=-3, vega_usd_per_vol_pt=5,
                                                   rho_usd_per_pct=1, delta_dollars=4000),
                    max_loss_per_unit=210, stop_loss=ExitRule(option_mark=stop, underlying_price=guard, description="s"),
                    take_profit=ExitRule(option_mark=target, description="t"))


def order(limit: float, contracts: int = 2) -> OrderRequest:
    return OrderRequest(ticker="XYZ", strategy=StrategyType.BULL_CALL_DEBIT, candidate_id="c1", limit_price=limit,
                        price_effect="debit",
                        legs=[OrderLeg(occ_symbol=A, side="buy", quantity=contracts, position_intent="buy_to_open"),
                              OrderLeg(occ_symbol=B, side="sell", quantity=contracts, position_intent="sell_to_open")])


def paper(tmp_path: Path, book: Book, p_mid: float = 0.0) -> PaperBroker:
    cfg = PaperFillCfg(fill_prob_at_mid=p_mid, commission_per_contract=0.65, seed=1)
    return PaperBroker(PositionLedger(tmp_path / "ledger.json", 100_000), cfg, book)


def test_net_prices() -> None:
    book = Book()
    assert order_prices(order(2.0), book.q) == pytest.approx((2.0, 2.2))
    mark, natural = position_prices(position(), book.q)  # type: ignore[misc]
    assert mark == pytest.approx(2.0) and natural == pytest.approx(2.9 - 1.1)


def test_marketable_order_fills_at_natural_and_charges_fees(tmp_path: Path) -> None:
    async def go() -> None:
        with clock.frozen(NOW):
            b = paper(tmp_path, Book())
            res = await b.open(position(), order(2.5))
            assert res.status is OrderStatus.FILLED and res.fill_price == pytest.approx(2.2)
            assert res.fees == pytest.approx(0.65 * 4)
            pos = b.ledger.data.positions[0]
            assert pos.entry_price == pytest.approx(2.2)
            assert b.ledger.data.cash == pytest.approx(100_000 - 2.2 * 100 * 2 - 2.6)

    asyncio.run(go())


def test_order_through_mid_rests_then_fills_when_market_comes_in(tmp_path: Path) -> None:
    async def go() -> None:
        with clock.frozen(NOW):
            book = Book()
            b = paper(tmp_path, book)
            res = await b.open(position(), order(1.9))
            assert res.status is OrderStatus.ACCEPTED and not b.ledger.data.positions and b.ledger.data.pending
            assert (await b.sync()) == []  # still working, nothing changed
            book.q[A] = LegQuote(2.6, 2.8)  # natural now 2.8 - 0.9 = 1.9 <= limit
            changes = await b.sync()
            assert changes[0].status is OrderStatus.FILLED and not b.ledger.data.pending
            assert b.ledger.data.positions[0].entry_price == pytest.approx(1.9)

    asyncio.run(go())


def test_day_order_expires_without_creating_a_position(tmp_path: Path) -> None:
    async def go() -> None:
        b = paper(tmp_path, Book())
        with clock.frozen(NOW):
            await b.open(position(), order(1.9))
        with clock.frozen(NOW + timedelta(days=1)):
            changes = await b.sync()
        assert changes[0].status is OrderStatus.EXPIRED and not b.ledger.data.positions
        assert b.ledger.data.cash == 100_000

    asyncio.run(go())


def test_fill_probability_at_mid(tmp_path: Path) -> None:
    async def go() -> None:
        with clock.frozen(NOW):
            assert (await paper(tmp_path / "a", Book(), p_mid=1.0).open(position(), order(2.0))).status \
                is OrderStatus.FILLED
            assert (await paper(tmp_path / "b", Book(), p_mid=0.0).open(position(), order(2.0))).status \
                is OrderStatus.ACCEPTED

    asyncio.run(go())


def test_close_lifecycle_and_realized_pnl_net_of_fees(tmp_path: Path) -> None:
    async def go() -> None:
        book = Book()
        b = paper(tmp_path, book)
        with clock.frozen(NOW):
            await b.open(position(), order(2.5))  # filled at 2.2, fees 2.6
            pos = b.ledger.data.positions[0]
            # An exit limit worse than the market can't fill: position goes to "closing"
            res = await b.close(pos, limit_price=5.0, reason="test")
            assert res.status is OrderStatus.ACCEPTED and pos.status == "closing"
            assert (await b.close(pos, 1.0, "again")).status is OrderStatus.REJECTED  # no double exits
        with clock.frozen(NOW + timedelta(days=1)):
            await b.sync()  # unfilled close expires -> live again
            assert pos.status == "open"
            res = await b.close(pos, limit_price=1.8, reason="stop")  # natural exit is 2.9 - 1.1 = 1.8
            assert res.status is OrderStatus.FILLED
            assert pos.status == "closed" and pos.realized_pnl == pytest.approx((1.8 - 2.2) * 200 - 2.6 - 2.6)

    asyncio.run(go())


class StubBroker(Broker):
    name = "stub"

    def __init__(self, ledger: PositionLedger, held: dict[str, int]) -> None:
        super().__init__(ledger)
        self.held = held

    async def get_account(self):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    async def _submit(self, order: OrderRequest) -> OrderResult:
        return OrderResult(client_order_id=order.client_order_id, broker=self.name, broker_order_id="b1",
                           status=OrderStatus.ACCEPTED, paper=True)

    async def _order_status(self, pending: PendingOrder) -> OrderUpdate:
        return OrderUpdate(status=OrderStatus.FILLED, fill_price=2.05)

    async def broker_positions(self) -> dict[str, int] | None:
        return self.held


def test_remote_style_accept_then_fill_and_reconcile(tmp_path: Path) -> None:
    async def go() -> None:
        with clock.frozen(NOW):
            b = StubBroker(PositionLedger(tmp_path / "l.json", 0), held={A: 2, B: -2})
            await b.open(position(), order(2.05))
            assert not b.ledger.data.positions  # accepted is NOT a position
            assert await b.reconcile() == []  # legs of a working order are not flagged
            await b.sync()
            assert b.ledger.data.positions[0].entry_price == pytest.approx(2.05)
            assert await b.reconcile() == []
            b.held = {A: 2, B: -1}
            issues = await b.reconcile()
            assert issues == [f"{B}: ledger -2 vs broker -1"]
            assert b.ledger.data.positions[0].reconcile_issue == issues[0]

    asyncio.run(go())


# ---- exit rules / streaming monitor ---------------------------------------------------


def _q(sym: str, bid: float, ask: float, at: datetime) -> Quote:
    return Quote(symbol=sym, last=(bid + ask) / 2, bid=bid, ask=ask, timestamp=at)


def test_exit_monitor_debounces_and_ignores_stale_quotes() -> None:
    cfg = ExitCfg(confirm_ticks=2, max_quote_age_s=10)
    mon = ExitMonitor(cfg)
    pos = position(stop=1.0)
    with clock.frozen(NOW):
        mon.update(_q(A, 1.4, 1.6, NOW))
        mon.update(_q(B, 0.5, 0.7, NOW))  # mid mark 1.5 - 0.6 = 0.9 <= stop 1.0
        assert mon.evaluate([pos]) == []  # first hit: wait for confirmation
        sig = mon.evaluate([pos])
        assert len(sig) == 1 and "stop-loss" in sig[0].reason
        assert sig[0].limit_price == pytest.approx(1.4 - 0.7)  # marketable natural exit
    with clock.frozen(NOW + timedelta(seconds=60)):
        assert mon.evaluate([pos]) == [] and mon.evaluate([pos]) == []  # quotes now stale: no decision


def test_take_profit_requires_executable_price() -> None:
    cfg = ExitCfg(target_trigger="natural")
    pos = position(target=3.5)
    # Mid mark 3.6 is above target but natural (3.2) is not: no exit
    assert exit_reason(pos, 3.6, 3.2, None, cfg) is None
    assert "take-profit" in (exit_reason(pos, 3.8, 3.5, None, cfg) or "")
    assert "take-profit" in (exit_reason(pos, 3.6, 3.2, None, ExitCfg(target_trigger="mid")) or "")


def test_underlying_guard() -> None:
    pos = position(stop=0.1, guard=95.0)
    assert "underlying guard" in (exit_reason(pos, 2.0, 1.9, 94.0, ExitCfg()) or "")
    assert exit_reason(pos, 2.0, 1.9, 96.0, ExitCfg()) is None
    assert exit_reason(pos, 2.0, 1.9, None, ExitCfg()) is None  # unknown spot: no guard decision
