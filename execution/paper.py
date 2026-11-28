"""Local paper-trading simulator (the default broker). No network, no real orders."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from core.schemas import AccountState, OrderRequest, OrderResult, OrderStatus, Position
from execution.base import Broker, PositionLedger
from quant.options_math import CONTRACT_MULTIPLIER as M


class PaperBroker(Broker):
    """
    Fills limit orders immediately at the limit price (the quant agent already models
    entry slippage into that price). Equity = cash + mark-to-market of open positions.
    """

    name = "paper"
    paper = True

    def __init__(self, ledger: PositionLedger) -> None:
        super().__init__(ledger)

    def _position_value(self, p: Position) -> float:
        """Signed liquidation value in USD (debit positions are assets, credits liabilities)."""
        mark = self.ledger.data.marks.get(p.position_id)
        if p.entry_price > 0:
            per_share = mark if mark is not None else p.entry_price
            return per_share * M * p.contracts
        cost_to_close = mark if mark is not None else -p.entry_price
        return -cost_to_close * M * p.contracts

    async def get_account(self) -> AccountState:
        open_pos = self.ledger.open_positions()
        equity = self.ledger.data.cash + sum(self._position_value(p) for p in open_pos)
        at_risk = sum(p.max_loss_per_unit * p.contracts for p in open_pos if p.entry_price < 0)
        sod = self.ledger.start_of_day_equity(equity)
        await self.ledger.save()
        return AccountState(equity=round(equity, 2), start_of_day_equity=round(sod, 2),
                            cash=round(self.ledger.data.cash, 2),
                            buying_power=round(max(self.ledger.data.cash - at_risk, 0.0), 2),
                            positions=list(open_pos))

    async def submit(self, order: OrderRequest) -> OrderResult:
        units = min(leg.quantity for leg in order.legs)
        cash_flow = order.limit_price * M * units
        self.ledger.data.cash += -cash_flow if order.price_effect == "debit" else cash_flow
        await self.ledger.save()
        return OrderResult(client_order_id=order.client_order_id, broker=self.name,
                           broker_order_id=f"paper-{uuid4().hex[:10]}", status=OrderStatus.FILLED,
                           paper=True, fill_price=order.limit_price, message="simulated fill at limit")

    async def close(self, position: Position, mark: float, reason: str) -> OrderResult:
        if position.entry_price > 0:
            self.ledger.data.cash += mark * M * position.contracts
            pnl = (mark - position.entry_price) * M * position.contracts
        else:
            self.ledger.data.cash -= mark * M * position.contracts
            pnl = (-position.entry_price - mark) * M * position.contracts
        for p in self.ledger.data.positions:
            if p.position_id == position.position_id:
                p.status, p.exit_price, p.realized_pnl = "closed", mark, round(pnl, 2)
        self.ledger.data.marks.pop(position.position_id, None)
        await self.ledger.save()
        return OrderResult(client_order_id=f"close-{position.position_id}", broker=self.name,
                           broker_order_id=f"paper-{uuid4().hex[:10]}", status=OrderStatus.FILLED, paper=True,
                           fill_price=mark, message=f"closed: {reason}; P&L ${pnl:,.2f}",
                           submitted_at=datetime.now(timezone.utc))
