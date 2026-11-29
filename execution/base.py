"""
Broker abstraction, strategy-level position ledger, order lifecycle and reconciliation.

Positions only enter the ledger on a **confirmed fill**. An order the broker accepts but
hasn't filled becomes a ``PendingOrder`` that ``sync()`` polls until it fills, is
cancelled/rejected, or expires at the end of the day. Closing works the same way: the
position sits in ``closing`` until the exit fills. ``reconcile()`` compares the
ledger's expected leg quantities with what the broker actually holds.
"""

from __future__ import annotations

import abc
import asyncio
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from core import clock
from core.schemas import (
    AccountState,
    OrderLeg,
    OrderRequest,
    OrderResult,
    OrderStatus,
    Position,
)
from quant.options_math import CONTRACT_MULTIPLIER as M


class PendingOrder(BaseModel):
    client_order_id: str
    broker_order_id: str | None
    kind: Literal["open", "close"]
    order: OrderRequest
    position: Position
    submitted_at: datetime
    reason: str = ""


class OrderUpdate(BaseModel):
    status: OrderStatus
    fill_price: float | None = None
    fees: float = 0.0
    message: str = ""


class LedgerFile(BaseModel):
    cash: float
    start_of_day: dict[str, float] = Field(default_factory=dict)  # ISO date -> equity
    positions: list[Position] = Field(default_factory=list)
    marks: dict[str, float] = Field(default_factory=dict)  # position_id -> per-share mark
    pending: dict[str, PendingOrder] = Field(default_factory=dict)  # client_order_id -> order


class PositionLedger:
    """The committee's view of its multi-leg positions (brokers only see legs)."""

    def __init__(self, path: Path, initial_cash: float) -> None:
        self.path = path
        self._lock = asyncio.Lock()
        if path.exists():
            self.data = LedgerFile.model_validate_json(path.read_text())
        else:
            self.data = LedgerFile(cash=initial_cash)

    async def save(self) -> None:
        async with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(self.data.model_dump_json(indent=2))
            tmp.replace(self.path)

    def start_of_day_equity(self, equity_now: float) -> float:
        return self.data.start_of_day.setdefault(clock.today().isoformat(), equity_now)

    def open_positions(self) -> list[Position]:
        """Positions eligible for exit checks (no close order working)."""
        return [p for p in self.data.positions if p.status == "open"]

    def live_positions(self) -> list[Position]:
        """Positions still carrying risk, including those with a working close."""
        return [p for p in self.data.positions if p.status in ("open", "closing")]

    def find(self, position_id: str) -> Position | None:
        return next((p for p in self.data.positions if p.position_id == position_id), None)


def closing_order(pos: Position, limit_price: float) -> OrderRequest:
    return OrderRequest(
        client_order_id=f"close-{pos.position_id}-{uuid4().hex[:6]}",
        ticker=pos.ticker, strategy=pos.strategy, candidate_id=pos.candidate_id,
        legs=[OrderLeg(occ_symbol=leg.occ_symbol, side="sell" if leg.side == "buy" else "buy",
                       quantity=leg.ratio * pos.contracts,
                       position_intent="sell_to_close" if leg.side == "buy" else "buy_to_close")
              for leg in pos.legs],
        limit_price=max(limit_price, 0.01),
        # Closing a debit position sells it (credit); closing a credit position costs a debit.
        price_effect="credit" if pos.entry_price > 0 else "debit",
    )


class Broker(abc.ABC):
    name: str = "abstract"
    paper: bool = True

    def __init__(self, ledger: PositionLedger) -> None:
        self.ledger = ledger

    # ---- adapter surface -------------------------------------------------------------

    @abc.abstractmethod
    async def get_account(self) -> AccountState: ...

    @abc.abstractmethod
    async def _submit(self, order: OrderRequest) -> OrderResult:
        """Place an order. Return FILLED (with fill_price) or ACCEPTED (working)."""

    @abc.abstractmethod
    async def _order_status(self, pending: PendingOrder) -> OrderUpdate:
        """Current state of a working order."""

    async def broker_positions(self) -> dict[str, int] | None:
        """OCC symbol -> signed contract quantity held at the broker; None if N/A."""
        return None

    def _on_fill(self, order: OrderRequest, units: int, price: float, fees: float) -> None:
        """Hook for cash accounting (paper broker)."""

    async def aclose(self) -> None:
        return None

    # ---- lifecycle -------------------------------------------------------------------

    async def open(self, position: Position, order: OrderRequest) -> OrderResult:
        res = await self._submit(order)
        if res.status is OrderStatus.FILLED and res.fill_price is not None:
            self._apply_open_fill(position, order, res.fill_price, res.fees)
        elif res.status is OrderStatus.ACCEPTED:
            self.ledger.data.pending[order.client_order_id] = PendingOrder(
                client_order_id=order.client_order_id, broker_order_id=res.broker_order_id, kind="open",
                order=order, position=position, submitted_at=clock.now())
        await self.ledger.save()
        return res

    async def close(self, position: Position, limit_price: float, reason: str) -> OrderResult:
        if position.status != "open":
            return OrderResult(client_order_id=f"close-{position.position_id}", broker=self.name, broker_order_id=None,
                               status=OrderStatus.REJECTED, paper=self.paper, message=f"position is {position.status}")
        order = closing_order(position, limit_price)
        res = await self._submit(order)
        if res.status is OrderStatus.FILLED and res.fill_price is not None:
            self._apply_close_fill(position, order, res.fill_price, res.fees, reason)
            res.message = f"closed ({reason}); P&L ${position.realized_pnl:,.2f}"
        elif res.status is OrderStatus.ACCEPTED:
            position.status = "closing"
            self.ledger.data.pending[order.client_order_id] = PendingOrder(
                client_order_id=order.client_order_id, broker_order_id=res.broker_order_id, kind="close",
                order=order, position=position, submitted_at=clock.now(), reason=reason)
        await self.ledger.save()
        return res

    async def sync(self) -> list[OrderResult]:
        """Poll every working order; apply fills, drop dead orders. Returns the changes."""
        changes: list[OrderResult] = []
        for cid, p in list(self.ledger.data.pending.items()):
            try:
                upd = await self._order_status(p)
            except Exception as exc:  # noqa: BLE001 - keep polling next time
                changes.append(OrderResult(client_order_id=cid, broker=self.name, broker_order_id=p.broker_order_id,
                                           status=OrderStatus.ACCEPTED, paper=self.paper,
                                           message=f"status check failed: {exc!r}"))
                continue
            if upd.status is OrderStatus.ACCEPTED:
                continue
            del self.ledger.data.pending[cid]
            pos = self.ledger.find(p.position.position_id) if p.kind == "close" else p.position
            if upd.status is OrderStatus.FILLED and upd.fill_price is not None and pos is not None:
                if p.kind == "open":
                    self._apply_open_fill(pos, p.order, upd.fill_price, upd.fees)
                else:
                    self._apply_close_fill(pos, p.order, upd.fill_price, upd.fees, p.reason)
            elif p.kind == "close" and pos is not None:
                pos.status = "open"  # exit didn't happen: the position is live again
            changes.append(OrderResult(client_order_id=cid, broker=self.name, broker_order_id=p.broker_order_id,
                                       status=upd.status, paper=self.paper, fill_price=upd.fill_price,
                                       fees=upd.fees, message=f"{p.kind}: {upd.message}"))
        if changes:
            await self.ledger.save()
        return changes

    async def reconcile(self) -> list[str]:
        """Compare ledger leg quantities with the broker's positions. Never auto-corrects."""
        actual = await self.broker_positions()
        if actual is None:
            return []
        expected: dict[str, int] = defaultdict(int)
        owners: dict[str, list[Position]] = defaultdict(list)
        for pos in self.ledger.live_positions():
            for leg in pos.legs:
                expected[leg.occ_symbol] += (1 if leg.side == "buy" else -1) * leg.ratio * pos.contracts
                owners[leg.occ_symbol].append(pos)
        # Working opening orders may fill at any moment; don't flag their legs.
        in_flight = {leg.occ_symbol for p in self.ledger.data.pending.values() for leg in p.order.legs}
        issues: list[str] = []
        for pos in self.ledger.live_positions():
            pos.reconcile_issue = None
        for sym in sorted(set(expected) | set(actual)):
            e, a = expected.get(sym, 0), actual.get(sym, 0)
            if e != a and sym not in in_flight:
                msg = f"{sym}: ledger {e:+d} vs broker {a:+d}"
                issues.append(msg)
                for pos in owners.get(sym, []):
                    pos.reconcile_issue = msg
        await self.ledger.save()
        return issues

    async def update_marks(self, marks: dict[str, float]) -> None:
        self.ledger.data.marks.update(marks)
        await self.ledger.save()

    # ---- fill application ------------------------------------------------------------

    def _apply_open_fill(self, pos: Position, order: OrderRequest, price: float, fees: float) -> None:
        units = min(leg.quantity for leg in order.legs) if order.legs else pos.contracts
        pos.entry_price = price if order.price_effect == "debit" else -price
        pos.entry_fees = round(fees, 2)
        pos.opened_at = clock.now()
        pos.status = "open"
        if self.ledger.find(pos.position_id) is None:
            self.ledger.data.positions.append(pos)
        self._on_fill(order, units, price, fees)

    def _apply_close_fill(self, pos: Position, order: OrderRequest, price: float, fees: float, reason: str) -> None:
        n = pos.contracts
        if pos.entry_price > 0:
            gross = (price - pos.entry_price) * M * n
        else:
            gross = (-pos.entry_price - price) * M * n
        pos.status, pos.exit_price, pos.exit_fees = "closed", price, round(fees, 2)
        pos.closed_at, pos.close_reason = clock.now(), reason
        pos.realized_pnl = round(gross - pos.entry_fees - fees, 2)
        self.ledger.data.marks.pop(pos.position_id, None)
        self._on_fill(order, n, price, fees)
