"""
Paper broker for shares in a cash account (no margin, no short selling).

* Buy: a limit order fills at the current ask if the ask is at or below the limit;
  otherwise it is not filled (the bot does not chase a price that has moved away).
* Sell (exit): fills at the current bid.
* Commissions are charged per order and included in realised P&L.
* A buy is refused outright if cost plus commission exceeds cash.
State lives in a JSON ledger (data/stock_ledger.json), so positions persist across runs.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from core import clock
from core.equity_schemas import EquityOrder, StockAccount, StockPosition
from core.schemas import OrderResult, OrderStatus


class _Ledger(BaseModel):
    cash: float
    start_of_day: dict[str, float] = Field(default_factory=dict)
    positions: list[StockPosition] = Field(default_factory=list)
    last_prices: dict[str, float] = Field(default_factory=dict)


class StockPaperBroker:
    name = "stock_paper"
    paper = True

    def __init__(self, path: Path, starting_cash: float, commission: float) -> None:
        self.path = path
        self.commission = commission
        self._lock = asyncio.Lock()
        self.data = _Ledger.model_validate_json(path.read_text()) if path.exists() else _Ledger(cash=starting_cash)

    async def save(self) -> None:
        async with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(self.data.model_dump_json(indent=2))
            tmp.replace(self.path)

    def open_positions(self) -> list[StockPosition]:
        return [p for p in self.data.positions if p.status == "open"]

    def mark(self, prices: dict[str, float]) -> None:
        self.data.last_prices.update(prices)

    def account(self) -> StockAccount:
        value = sum(p.shares * self.data.last_prices.get(p.ticker, p.entry_price) for p in self.open_positions())
        equity = self.data.cash + value
        sod = self.data.start_of_day.setdefault(clock.today().isoformat(), equity)
        return StockAccount(cash=round(self.data.cash, 2), equity=round(equity, 2), start_of_day_equity=round(sod, 2),
                            positions=list(self.open_positions()))

    def trades_today(self) -> int:
        today = clock.today()
        return sum(1 for p in self.data.positions if p.opened_at.date() == today)

    async def buy(self, order: EquityOrder, ask: float, stop: float, target: float | None, atr: float) -> OrderResult:
        def result(status: OrderStatus, msg: str, price: float | None = None, fees: float = 0.0) -> OrderResult:
            return OrderResult(client_order_id=order.client_order_id, broker=self.name,
                               broker_order_id=f"paper-{uuid4().hex[:10]}", status=status, paper=True,
                               fill_price=price, fees=fees, message=msg)

        if ask > order.limit_price:
            return result(OrderStatus.REJECTED, f"ask {ask:.2f} above limit {order.limit_price:.2f}: not chased")
        cost = ask * order.shares + self.commission
        if cost > self.data.cash:
            return result(OrderStatus.REJECTED, f"needs ${cost:,.2f} but only ${self.data.cash:,.2f} cash (no margin)")
        self.data.cash -= cost
        self.data.positions.append(StockPosition(ticker=order.ticker, shares=order.shares, entry_price=ask,
                                                 entry_fees=self.commission, stop=stop, target=target,
                                                 highest_close=ask, atr_at_entry=atr, opened_at=clock.now()))
        self.data.last_prices[order.ticker] = ask
        await self.save()
        return result(OrderStatus.FILLED, f"bought {order.shares} {order.ticker} at {ask:.2f}", ask, self.commission)

    async def sell(self, pos: StockPosition, bid: float, reason: str) -> OrderResult:
        proceeds = bid * pos.shares - self.commission
        self.data.cash += proceeds
        pos.status, pos.exit_price, pos.exit_fees = "closed", bid, self.commission
        pos.closed_at, pos.close_reason = clock.now(), reason
        pos.realized_pnl = round((bid - pos.entry_price) * pos.shares - pos.entry_fees - self.commission, 2)
        self.data.last_prices[pos.ticker] = bid
        await self.save()
        return OrderResult(client_order_id=f"exit-{pos.position_id}", broker=self.name,
                           broker_order_id=f"paper-{uuid4().hex[:10]}", status=OrderStatus.FILLED, paper=True,
                           fill_price=bid, fees=self.commission,
                           message=f"sold {pos.shares} {pos.ticker} at {bid:.2f} ({reason}); P&L ${pos.realized_pnl:,.2f}")
