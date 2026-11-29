"""
Remote paper brokers: Alpaca (paper endpoint) and Tradier (sandbox).

Both are locked to their paper/sandbox base URLs. Orders that are accepted but not yet
filled become pending orders. ``sync()`` polls their status and only opens (or closes)
a ledger position on an actual fill, at the broker's reported average price.
``broker_positions()`` feeds ``reconcile()``.

Not exercised against live accounts in this repo's tests (no credentials). Field names
follow the vendors' documented REST APIs; verify them with a 1-lot paper order before
relying on them, particularly Alpaca's sign convention for multi-leg credit limits.
"""

from __future__ import annotations

import math
import os
from functools import reduce
from typing import Any

import httpx

from config.settings import AlpacaCfg, TradierCfg
from core.schemas import AccountState, OrderRequest, OrderResult, OrderStatus
from execution.base import Broker, OrderUpdate, PendingOrder, PositionLedger


def _require(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        raise RuntimeError(f"environment variable {name} is not set")
    return v


_ALPACA_STATUS = {
    "filled": OrderStatus.FILLED,
    "canceled": OrderStatus.CANCELLED,
    "expired": OrderStatus.EXPIRED,
    "rejected": OrderStatus.REJECTED,
    "done_for_day": OrderStatus.EXPIRED,
}
_TRADIER_STATUS = {
    "filled": OrderStatus.FILLED,
    "canceled": OrderStatus.CANCELLED,
    "expired": OrderStatus.EXPIRED,
    "rejected": OrderStatus.REJECTED,
}


def _price(v: Any) -> float | None:
    try:
        return abs(float(v)) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


class AlpacaPaperBroker(Broker):
    """POST /v2/orders (order_class mleg), GET /v2/orders/{id}, GET /v2/positions, GET /v2/account."""

    name = "alpaca_paper"
    paper = True

    def __init__(self, cfg: AlpacaCfg, ledger: PositionLedger) -> None:
        super().__init__(ledger)
        if "paper-api" not in cfg.base_url:
            raise ValueError("AlpacaPaperBroker only accepts the paper-api endpoint")
        self._c = httpx.AsyncClient(
            base_url=cfg.base_url, timeout=15.0,
            headers={"APCA-API-KEY-ID": _require(cfg.key_id_env), "APCA-API-SECRET-KEY": _require(cfg.secret_env)},
        )

    async def get_account(self) -> AccountState:
        r = await self._c.get("/v2/account")
        r.raise_for_status()
        a = r.json()
        equity = float(a["equity"])
        return AccountState(
            equity=equity, start_of_day_equity=float(a.get("last_equity") or equity), cash=float(a["cash"]),
            buying_power=float(a.get("options_buying_power") or a.get("buying_power") or 0.0),
            positions=self.ledger.live_positions(),
        )

    async def _submit(self, order: OrderRequest) -> OrderResult:
        units = reduce(math.gcd, (leg.quantity for leg in order.legs))
        credit = order.price_effect == "credit"
        body = {
            "order_class": "mleg", "type": "limit", "time_in_force": "day", "client_order_id": order.client_order_id,
            "qty": str(units),
            # Alpaca convention: a negative net limit price denotes a credit.
            "limit_price": f"{-order.limit_price if credit else order.limit_price:.2f}",
            "legs": [{"symbol": leg.occ_symbol, "side": leg.side, "position_intent": leg.position_intent,
                      "ratio_qty": str(leg.quantity // units)} for leg in order.legs],
        }
        r = await self._c.post("/v2/orders", json=body)
        data = r.json() if r.content else {}
        if r.status_code >= 300:
            return OrderResult(client_order_id=order.client_order_id, broker=self.name, broker_order_id=None,
                               status=OrderStatus.REJECTED, paper=True, message=str(data))
        status = _ALPACA_STATUS.get(str(data.get("status")), OrderStatus.ACCEPTED)
        return OrderResult(client_order_id=order.client_order_id, broker=self.name, broker_order_id=data.get("id"),
                           status=status, paper=True, fill_price=_price(data.get("filled_avg_price")),
                           message=str(data.get("status")))

    async def _order_status(self, pending: PendingOrder) -> OrderUpdate:
        r = await self._c.get(f"/v2/orders/{pending.broker_order_id}")
        r.raise_for_status()
        d = r.json()
        raw = str(d.get("status"))
        status = _ALPACA_STATUS.get(raw, OrderStatus.ACCEPTED)  # new/accepted/partially_filled keep working
        fill = None
        if status is OrderStatus.FILLED:
            fill = _price(d.get("filled_avg_price")) or pending.order.limit_price
        return OrderUpdate(status=status, fill_price=fill, message=raw)

    async def broker_positions(self) -> dict[str, int] | None:
        r = await self._c.get("/v2/positions")
        r.raise_for_status()
        out: dict[str, int] = {}
        for p in r.json():
            if p.get("asset_class") not in (None, "us_option"):
                continue
            qty = int(float(p.get("qty", 0)))
            if p.get("side") == "short" and qty > 0:
                qty = -qty
            out[p["symbol"]] = qty
        return out

    async def aclose(self) -> None:
        await self._c.aclose()


class TradierSandboxBroker(Broker):
    """POST /accounts/{id}/orders (class=multileg), GET .../orders/{oid}, GET .../positions, GET .../balances."""

    name = "tradier_sandbox"
    paper = True

    def __init__(self, cfg: TradierCfg, ledger: PositionLedger) -> None:
        super().__init__(ledger)
        if "sandbox" not in cfg.base_url:
            raise ValueError("TradierSandboxBroker only accepts the sandbox endpoint")
        self.account_id = _require(cfg.account_id_env)
        self._c = httpx.AsyncClient(base_url=cfg.base_url, timeout=15.0,
                                    headers={"Authorization": f"Bearer {cfg.api_key()}", "Accept": "application/json"})

    async def get_account(self) -> AccountState:
        r = await self._c.get(f"/accounts/{self.account_id}/balances")
        r.raise_for_status()
        b = r.json()["balances"]
        equity = float(b["total_equity"])
        bp = (b.get("margin") or {}).get("option_buying_power") or (b.get("cash") or {}).get("cash_available")
        return AccountState(equity=equity, start_of_day_equity=self.ledger.start_of_day_equity(equity),
                            cash=float(b.get("total_cash") or 0.0), buying_power=float(bp or 0.0),
                            positions=self.ledger.live_positions())

    async def _submit(self, order: OrderRequest) -> OrderResult:
        form: dict[str, str] = {"class": "multileg", "symbol": order.ticker, "type": order.price_effect,
                                "duration": "day", "price": f"{order.limit_price:.2f}", "tag": order.client_order_id[:255]}
        for i, leg in enumerate(order.legs):
            form[f"option_symbol[{i}]"] = leg.occ_symbol
            form[f"side[{i}]"] = leg.position_intent
            form[f"quantity[{i}]"] = str(leg.quantity)
        r = await self._c.post(f"/accounts/{self.account_id}/orders", data=form)
        data = r.json() if r.content else {}
        o = data.get("order") or {}
        ok = r.status_code < 300 and o.get("status") == "ok"
        return OrderResult(client_order_id=order.client_order_id, broker=self.name,
                           broker_order_id=str(o["id"]) if o.get("id") else None,
                           status=OrderStatus.ACCEPTED if ok else OrderStatus.REJECTED, paper=True, message=str(data))

    async def _order_status(self, pending: PendingOrder) -> OrderUpdate:
        r = await self._c.get(f"/accounts/{self.account_id}/orders/{pending.broker_order_id}")
        r.raise_for_status()
        o = r.json().get("order") or {}
        raw = str(o.get("status"))
        status = _TRADIER_STATUS.get(raw, OrderStatus.ACCEPTED)  # open/partially_filled/pending keep working
        fill = None
        if status is OrderStatus.FILLED:
            fill = _price(o.get("avg_fill_price")) or pending.order.limit_price
        return OrderUpdate(status=status, fill_price=fill, message=raw)

    async def broker_positions(self) -> dict[str, int] | None:
        r = await self._c.get(f"/accounts/{self.account_id}/positions")
        r.raise_for_status()
        raw = (r.json().get("positions") or {})
        rows = raw.get("position") if isinstance(raw, dict) else None
        rows = rows if isinstance(rows, list) else ([rows] if rows else [])
        return {p["symbol"]: int(float(p["quantity"])) for p in rows if len(str(p.get("symbol", ""))) > 10}

    async def aclose(self) -> None:
        await self._c.aclose()
