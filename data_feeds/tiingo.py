"""
Tiingo end-of-day prices (https://www.tiingo.com/documentation/end-of-day). Needs a free API key.

Prices are taken as traded, with dividends and splits as separate events, so a paper portfolio can
be credited exactly as a real one would. Symbols use a dash for share classes (BRK-B).
"""

from __future__ import annotations

import os
from datetime import date
from typing import Any

import httpx
from pydantic import BaseModel


class EodBar(BaseModel):
    day: date
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    dividend: float = 0.0  # cash per share, on the ex-date
    split: float = 1.0  # 4.0 = each share became four, before this day's open


def parse_eod(rows: list[dict[str, Any]]) -> list[EodBar]:
    out = [EodBar(day=date.fromisoformat(str(r["date"])[:10]), open=r["open"], high=r["high"], low=r["low"],
                  close=r["close"], volume=r.get("volume") or 0, dividend=r.get("divCash") or 0.0,
                  split=r.get("splitFactor") or 1.0) for r in rows]
    return sorted(out, key=lambda b: b.day)


class TiingoEod:
    name = "tiingo"

    def __init__(self, api_key_env: str = "TIINGO_API_KEY", base_url: str = "https://api.tiingo.com",
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        key = os.environ.get(api_key_env, "").strip()
        if not key:
            raise RuntimeError(f"{api_key_env} is not set. Get a free key at tiingo.com and put it in .env "
                               f"(on GitHub: a repository secret named {api_key_env}).")
        self._client = httpx.AsyncClient(base_url=base_url, headers={"Authorization": f"Token {key}"}, timeout=30,
                                         transport=transport)

    async def history(self, ticker: str, start: date) -> list[EodBar]:
        r = await self._client.get(f"/tiingo/daily/{ticker.replace('.', '-')}/prices",
                                   params={"startDate": start.isoformat(), "format": "json"})
        if r.status_code in (401, 403):
            raise RuntimeError("Tiingo refused the API key: check TIINGO_API_KEY")
        if r.status_code == 429:
            raise RuntimeError("Tiingo's free request limit was reached: try again in an hour")
        r.raise_for_status()
        data = r.json()
        if not isinstance(data, list):
            raise RuntimeError(f"unexpected Tiingo answer for {ticker}: {str(data)[:120]}")
        return parse_eod(data)

    async def aclose(self) -> None:
        await self._client.aclose()
