"""
Remote paper brokers: Alpaca (paper endpoint) and Tradier (sandbox).

Both are restricted to their paper/sandbox base URLs at construction time. They are
not exercised by this repo's tests (no credentials) - place a 1-lot test order from
each before trusting them, and confirm multi-leg order fields against current docs.
"""

from __future__ import annotations

import math
import os
from functools import reduce
from typing import Any

import httpx

from config.settings import AlpacaCfg, TradierCfg
from core.schemas import AccountState, OrderRequest, OrderResult, OrderStatus, Position
from execution.base import Broker, PositionLedger, closing_legs


def _require(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        raise RuntimeError(f"environment variable {name} is not set")
    return v


class AlpacaPaperBroker(Broker):
    """POST /v2/orders with ``order_class: mleg``; GET /v2/account for equity."""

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
            positions=self.ledger.open_positions(),
        )

    async def _post_mleg(self, client_id: str, legs: list[dict[str, Any]], limit: float, credit: bool) -> OrderResult:
        units = reduce(math.gcd, (int(leg["quantity"]) for leg in legs))
        body = {
            "order_class": "mleg", "type": "limit", "time_in_force": "day", "client_order_id": client_id,
            "qty": str(units),
            # Alpaca convention: negative net limit price denotes a credit.
            "limit_price": f"{-limit if credit else limit:.2f}",
            "legs": [{"symbol": leg["occ_symbol"], "side": leg["side"], "position_intent": leg["position_intent"],
                      "ratio_qty": str(int(leg["quantity"]) // units)} for leg in legs],
        }
        r = await self._c.post("/v2/orders", json=body)
        ok = r.status_code < 300
        data = r.json() if r.content else {}
        return OrderResult(client_order_id=client_id, broker=self.name, broker_order_id=data.get("id"),
                           status=OrderStatus.ACCEPTED if ok else OrderStatus.REJECTED, paper=True,
                           message=str(data.get("status") if ok else data))

    async def submit(self, order: OrderRequest) -> OrderResult:
        legs = [leg.model_dump() for leg in order.legs]
        return await self._post_mleg(order.client_order_id, legs, order.limit_price, order.price_effect == "credit")

    async def close(self, position: Position, mark: float, reason: str) -> OrderResult:
        # Closing a debit position sells it (credit); closing a credit position costs a debit.
        return await self._post_mleg(f"close-{position.position_id}", closing_legs(position), max(mark, 0.01),
                                     credit=position.entry_price > 0)

    async def aclose(self) -> None:
        await self._c.aclose()


class TradierSandboxBroker(Broker):
    """POST /accounts/{id}/orders with ``class=multileg``; GET /accounts/{id}/balances."""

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
                            positions=self.ledger.open_positions())

    async def _post_multileg(self, symbol: str, legs: list[dict[str, Any]], price: float, effect: str) -> OrderResult:
        form: dict[str, str] = {"class": "multileg", "symbol": symbol, "type": effect, "duration": "day",
                                "price": f"{price:.2f}"}
        for i, leg in enumerate(legs):
            form[f"option_symbol[{i}]"] = str(leg["occ_symbol"])
            form[f"side[{i}]"] = str(leg["position_intent"])
            form[f"quantity[{i}]"] = str(leg["quantity"])
        r = await self._c.post(f"/accounts/{self.account_id}/orders", data=form)
        data = r.json() if r.content else {}
        order = data.get("order") or {}
        ok = r.status_code < 300 and order.get("status") == "ok"
        return OrderResult(client_order_id=str(order.get("id") or ""), broker=self.name,
                           broker_order_id=str(order.get("id")) if order.get("id") else None,
                           status=OrderStatus.ACCEPTED if ok else OrderStatus.REJECTED, paper=True,
                           message=str(data))

    async def submit(self, order: OrderRequest) -> OrderResult:
        res = await self._post_multileg(order.ticker, [leg.model_dump() for leg in order.legs],
                                        order.limit_price, order.price_effect)
        res.client_order_id = order.client_order_id
        return res

    async def close(self, position: Position, mark: float, reason: str) -> OrderResult:
        effect = "credit" if position.entry_price > 0 else "debit"
        return await self._post_multileg(position.ticker, closing_legs(position), max(mark, 0.01), effect)

    async def aclose(self) -> None:
        await self._c.aclose()
