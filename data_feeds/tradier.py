"""
Tradier market-data adapter (REST for chains/history, WebSocket for streaming quotes).

Endpoints used (Tradier Brokerage API v1):
  GET  /markets/quotes?symbols=
  GET  /markets/history?symbol=&interval=daily&start=&end=
  GET  /markets/options/expirations?symbol=
  GET  /markets/options/chains?symbol=&expiration=&greeks=true
  POST /markets/events/session      -> {"stream": {"sessionid": ...}}
  WSS  wss://ws.tradier.com/v1/markets/events

Auth: ``Authorization: Bearer <TRADIER_API_KEY>``. Not exercised in this repo's tests
(no credentials); verify against your account before relying on it.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import date, datetime, timedelta, timezone
from typing import Any

import httpx

from config.settings import TradierCfg
from core.schemas import Bar, OptionChain, OptionContract, OptionKind, Quote
from data_feeds.base import MarketDataProvider


def _as_list(x: Any) -> list[Any]:
    """Tradier returns a bare object instead of a 1-element list; normalise."""
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


class TradierMarketData(MarketDataProvider):
    name = "tradier"

    def __init__(self, cfg: TradierCfg) -> None:
        self.cfg = cfg
        self._client = httpx.AsyncClient(
            base_url=cfg.base_url,
            headers={"Authorization": f"Bearer {cfg.api_key()}", "Accept": "application/json"},
            timeout=httpx.Timeout(15.0),
        )

    async def _get(self, path: str, **params: Any) -> dict[str, Any]:
        resp = await self._client.get(path, params=params)
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        return data

    async def get_quote(self, symbol: str) -> Quote:
        data = await self._get("/markets/quotes", symbols=symbol)
        q = _as_list((data.get("quotes") or {}).get("quote"))
        if not q:
            raise LookupError(f"no quote for {symbol}")
        row = q[0]
        return Quote(symbol=symbol, last=float(row["last"]), bid=row.get("bid"), ask=row.get("ask"))

    async def get_daily_bars(self, symbol: str, lookback_days: int) -> list[Bar]:
        end = datetime.now(timezone.utc).date()
        start = end - timedelta(days=int(lookback_days * 1.5) + 10)
        data = await self._get("/markets/history", symbol=symbol, interval="daily",
                               start=start.isoformat(), end=end.isoformat())
        rows = _as_list((data.get("history") or {}).get("day"))
        bars = [
            Bar(day=date.fromisoformat(r["date"]), open=float(r["open"]), high=float(r["high"]),
                low=float(r["low"]), close=float(r["close"]), volume=int(r.get("volume") or 0))
            for r in rows
        ]
        return bars[-lookback_days:]

    async def get_expirations(self, symbol: str) -> list[date]:
        data = await self._get("/markets/options/expirations", symbol=symbol, includeAllRoots="false")
        return [date.fromisoformat(d) for d in _as_list((data.get("expirations") or {}).get("date"))]

    async def get_option_chain(self, symbol: str, expiration: date) -> OptionChain:
        quote = await self.get_quote(symbol)
        data = await self._get("/markets/options/chains", symbol=symbol,
                               expiration=expiration.isoformat(), greeks="true")
        contracts: list[OptionContract] = []
        for o in _as_list((data.get("options") or {}).get("option")):
            if o.get("bid") is None or o.get("ask") is None:
                continue
            greeks = o.get("greeks") or {}
            contracts.append(
                OptionContract(
                    symbol=o["symbol"], underlying=symbol,
                    kind=OptionKind.CALL if o["option_type"] == "call" else OptionKind.PUT,
                    strike=float(o["strike"]), expiration=expiration,
                    bid=float(o["bid"]), ask=float(o["ask"]), last=o.get("last"),
                    volume=int(o.get("volume") or 0), open_interest=int(o.get("open_interest") or 0),
                    vendor_iv=greeks.get("mid_iv"),
                )
            )
        return OptionChain(underlying=symbol, spot=quote.last, as_of=datetime.now(timezone.utc),
                           contracts=contracts)

    async def stream_quotes(self, symbols: list[str]) -> AsyncIterator[Quote]:
        import websockets  # local import: optional dependency for streaming only

        async with httpx.AsyncClient(
            base_url=self.cfg.stream_base_url,
            headers={"Authorization": f"Bearer {self.cfg.api_key()}", "Accept": "application/json"},
        ) as c:
            resp = await c.post("/markets/events/session")
            resp.raise_for_status()
            session_id = resp.json()["stream"]["sessionid"]

        async with websockets.connect(self.cfg.ws_url, ping_interval=20) as ws:
            await ws.send(json.dumps({"symbols": symbols, "sessionid": session_id,
                                      "filter": ["quote", "trade"], "linebreak": True}))
            async for raw in ws:
                for line in str(raw).splitlines():
                    msg = json.loads(line)
                    if msg.get("type") == "trade" and msg.get("price"):
                        yield Quote(symbol=msg["symbol"], last=float(msg["price"]))
                    elif msg.get("type") == "quote" and msg.get("bid") and msg.get("ask"):
                        bid, ask = float(msg["bid"]), float(msg["ask"])
                        yield Quote(symbol=msg["symbol"], last=(bid + ask) / 2, bid=bid, ask=ask)

    async def aclose(self) -> None:
        await self._client.aclose()
