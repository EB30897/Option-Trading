"""Broker abstraction + a local position ledger shared by every broker adapter."""

from __future__ import annotations

import abc
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from core.schemas import AccountState, OrderRequest, OrderResult, Position


class LedgerFile(BaseModel):
    cash: float
    start_of_day: dict[str, float] = Field(default_factory=dict)  # ISO date -> equity
    positions: list[Position] = Field(default_factory=list)
    marks: dict[str, float] = Field(default_factory=dict)  # position_id -> per-share mark


class PositionLedger:
    """
    Strategy-level positions as the committee sees them (multi-leg, with stops/targets).
    Brokers report legs individually; this ledger keeps the committee's view.
    """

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
        today = datetime.now(timezone.utc).date().isoformat()
        return self.data.start_of_day.setdefault(today, equity_now)

    def open_positions(self) -> list[Position]:
        return [p for p in self.data.positions if p.status == "open"]


class Broker(abc.ABC):
    name: str = "abstract"
    paper: bool = True

    def __init__(self, ledger: PositionLedger) -> None:
        self.ledger = ledger

    @abc.abstractmethod
    async def get_account(self) -> AccountState: ...

    @abc.abstractmethod
    async def submit(self, order: OrderRequest) -> OrderResult: ...

    @abc.abstractmethod
    async def close(self, position: Position, mark: float, reason: str) -> OrderResult: ...

    async def record_open(self, position: Position) -> None:
        self.ledger.data.positions.append(position)
        await self.ledger.save()

    async def update_marks(self, marks: dict[str, float]) -> None:
        self.ledger.data.marks.update(marks)
        await self.ledger.save()

    async def aclose(self) -> None:
        return None


def closing_legs(position: Position) -> list[dict[str, object]]:
    return [
        {"occ_symbol": leg.occ_symbol, "side": "sell" if leg.side == "buy" else "buy",
         "quantity": leg.ratio * position.contracts,
         "position_intent": "sell_to_close" if leg.side == "buy" else "buy_to_close"}
        for leg in position.legs
    ]


def dumps(obj: object) -> str:
    return json.dumps(obj, default=str)
