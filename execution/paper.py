"""
Local paper-trading simulator (the default broker). No network, no real orders.

Fill model, per attempt, for a limit order with net price L, using live leg quotes:

* **Marketable** (debit L >= natural, or credit L <= natural): fills at the natural price.
* **Between mid and natural**: fills at L with probability
  ``p_mid + (1 - p_mid) * (distance from mid / half-spread)``.
* **Worse than mid** (for us): never fills.

Unfilled orders keep working: each ``sync()`` re-attempts against fresh quotes, and
day orders expire once the date rolls. Commissions are charged per contract and per
order, and are included in realised P&L.
"""

from __future__ import annotations

import random
from uuid import uuid4

from config.settings import PaperFillCfg
from core import clock
from core.schemas import AccountState, OrderRequest, OrderResult, OrderStatus, Position
from execution.base import Broker, OrderUpdate, PendingOrder, PositionLedger
from execution.pricing import QuoteSource, order_prices, order_units
from quant.options_math import CONTRACT_MULTIPLIER as M


class PaperBroker(Broker):
    name = "paper"
    paper = True

    def __init__(self, ledger: PositionLedger, cfg: PaperFillCfg, quotes: QuoteSource) -> None:
        super().__init__(ledger)
        self.cfg = cfg
        self.quotes = quotes
        self.rng = random.Random(cfg.seed)

    # ---- fill model --------------------------------------------------------------------

    def fees_for(self, order: OrderRequest) -> float:
        return self.cfg.commission_per_contract * sum(leg.quantity for leg in order.legs) + self.cfg.fee_per_order

    async def try_fill(self, order: OrderRequest) -> tuple[float | None, str]:
        quotes = await self.quotes([leg.occ_symbol for leg in order.legs])
        prices = order_prices(order, quotes)
        if prices is None:
            return None, "no quote for every leg"
        mid, natural = prices
        L = order.limit_price
        if order.price_effect == "debit":
            if L >= natural:
                return round(natural, 2), f"marketable: paid natural {natural:.2f}"
            gap, room = L - mid, natural - mid
        else:
            if L <= natural:
                return round(natural, 2), f"marketable: received natural {natural:.2f}"
            gap, room = mid - L, mid - natural
        if gap < 0:
            return None, f"limit {L:.2f} is through the mid {mid:.2f}; resting"
        p = self.cfg.fill_prob_at_mid + (1 - self.cfg.fill_prob_at_mid) * (gap / room if room > 0 else 1.0)
        if self.rng.random() < p:
            return L, f"filled at limit (p={p:.2f}, mid {mid:.2f}, natural {natural:.2f})"
        return None, f"not filled this attempt (p={p:.2f}, mid {mid:.2f}, natural {natural:.2f})"

    async def _submit(self, order: OrderRequest) -> OrderResult:
        price, msg = await self.try_fill(order)
        if price is None:
            return OrderResult(client_order_id=order.client_order_id, broker=self.name,
                               broker_order_id=f"paper-{uuid4().hex[:10]}", status=OrderStatus.ACCEPTED,
                               paper=True, message=f"working: {msg}")
        return OrderResult(client_order_id=order.client_order_id, broker=self.name,
                           broker_order_id=f"paper-{uuid4().hex[:10]}", status=OrderStatus.FILLED, paper=True,
                           fill_price=price, fees=round(self.fees_for(order), 2), message=msg)

    async def _order_status(self, pending: PendingOrder) -> OrderUpdate:
        if pending.submitted_at.date() < clock.today():
            return OrderUpdate(status=OrderStatus.EXPIRED, message="day order expired unfilled")
        price, msg = await self.try_fill(pending.order)
        if price is None:
            return OrderUpdate(status=OrderStatus.ACCEPTED, message=msg)
        return OrderUpdate(status=OrderStatus.FILLED, fill_price=price, fees=round(self.fees_for(pending.order), 2),
                           message=msg)

    def _on_fill(self, order: OrderRequest, units: int, price: float, fees: float) -> None:
        cash = price * M * order_units(order)
        self.ledger.data.cash += (-cash if order.price_effect == "debit" else cash) - fees

    # ---- account -----------------------------------------------------------------------

    def _position_value(self, p: Position) -> float:
        """Signed liquidation value in USD (debit positions are assets, credits liabilities)."""
        mark = self.ledger.data.marks.get(p.position_id)
        if p.entry_price > 0:
            return (mark if mark is not None else p.entry_price) * M * p.contracts
        return -(mark if mark is not None else -p.entry_price) * M * p.contracts

    async def get_account(self) -> AccountState:
        live = self.ledger.live_positions()
        equity = self.ledger.data.cash + sum(self._position_value(p) for p in live)
        at_risk = sum(p.max_loss_per_unit * p.contracts for p in live if p.entry_price < 0)
        # Cash reserved by working opening orders (debit premium or credit-spread margin)
        reserved = sum(p.position.max_loss_per_unit * p.position.contracts
                       for p in self.ledger.data.pending.values() if p.kind == "open")
        sod = self.ledger.start_of_day_equity(equity)
        await self.ledger.save()
        return AccountState(equity=round(equity, 2), start_of_day_equity=round(sod, 2),
                            cash=round(self.ledger.data.cash, 2),
                            buying_power=round(max(self.ledger.data.cash - at_risk - reserved, 0.0), 2),
                            positions=list(live))
