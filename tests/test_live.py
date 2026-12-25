"""Live monitor: valuation, market hours, failures, and the local page. All offline."""

from __future__ import annotations

import asyncio
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Sequence
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from config.settings import load_settings
from core import clock
from data_feeds.tiingo import EodBar, LiveQuote, parse_iex
from equity import live
from equity.engine import Holding
from equity.paper_record import Record, start_record

CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
OPEN = datetime(2026, 1, 6, 16, tzinfo=timezone.utc)  # Tuesday 11:00 in New York


def record() -> Record:
    d = date(2026, 1, 5)
    rec = start_record(load_settings(CONFIG), EodBar(day=d, open=500, high=500, low=500, close=500))
    rec.state.last_day, rec.state.cash = d, 8_000
    rec.state.holdings["AAPL"] = Holding(ticker="AAPL", shares=20, entry=100, entry_day=d, stop=95, target=115,
                                         highest_close=100, atr=2, risk0=5, last=100)
    rec.state.curve, rec.benchmark.curve = [(d, 10_000)], [(d, 10_000)]
    return rec


def quote(t: str, last: float, at: datetime = OPEN, **kw: float) -> LiveQuote:
    return LiveQuote(ticker=t, last=last, prev_close=kw.pop("prev", 100), at=at, **kw)


def test_values_account_at_live_prices_without_changing_the_record() -> None:
    rec = record()
    before = rec.model_dump_json()
    v = live.build_view(rec, {"AAPL": quote("AAPL", 110), "SPY": quote("SPY", 505, prev=500)}, OPEN)
    assert v.account == 10_200 and v.account_day == pytest.approx(0.02) and v.market == "US market open"
    assert v.fund_day == pytest.approx(0.01) and v.holdings[0].note == ""
    assert live.build_view(rec, {"AAPL": quote("AAPL", 97, low=94.9)}, OPEN).holdings[0].note == "touched its stop"
    assert live.build_view(rec, {"AAPL": quote("AAPL", 112, high=115.2)}, OPEN).holdings[0].note == "touched its target"
    old = live.build_view(rec, {"AAPL": quote("AAPL", 50, at=datetime(2026, 1, 5, 20, tzinfo=timezone.utc))}, OPEN)
    assert old.account == 10_000 and "holiday" in old.market  # a stale quote is not news
    assert rec.model_dump_json() == before


def test_market_hours_follow_new_york_daylight_saving() -> None:
    def at(m: int, d: int, h: int, mi: int) -> bool:
        return live.market_open(datetime(2026, m, d, h, mi, tzinfo=timezone.utc))

    assert at(1, 6, 14, 30) and not at(1, 6, 14, 29) and not at(1, 6, 21, 0)
    assert at(7, 7, 13, 30) and not at(7, 7, 20, 0) and not at(1, 10, 16, 0)


def test_iex_rows_without_a_price_are_skipped() -> None:
    row: dict[str, Any] = {"ticker": "brk-b", "tngoLast": 5, "prevClose": 4, "timestamp": "2026-01-06T11:00:00-05:00", "low": None}
    got = parse_iex([row, {"ticker": "X", "tngoLast": None, "last": None, "prevClose": 1, "timestamp": row["timestamp"]}])
    assert list(got) == ["BRK.B"] and got["BRK.B"].at == OPEN


class Source:
    def __init__(self) -> None:
        self.fail, self.calls = False, 0

    async def live(self, tickers: Sequence[str]) -> dict[str, LiveQuote]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("Tiingo's free request limit was reached")
        return {"AAPL": quote("AAPL", 94, low=94), "SPY": quote("SPY", 500, prev=500)}


def test_monitor_keeps_last_prices_on_failure_and_sleeps_when_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(live, "github_record", lambda: record())
    mon, src = live.Monitor(load_settings(CONFIG), tmp_path / "r.json", 1), Source()
    assert mon.poll == live.MIN_POLL

    async def go() -> None:
        with clock.frozen(OPEN):
            await mon.tick(src)  # type: ignore[arg-type]
            await mon.tick(src)  # type: ignore[arg-type]
            assert len(mon.view.events) == 1 and mon.view.account == 9_880  # told once, not every tick
            src.fail = True
            await mon.tick(src)  # type: ignore[arg-type]
            assert "limit" in mon.view.problem and mon.view.account == 9_880 and mon.view.checked_at == OPEN
        calls = src.calls
        with clock.frozen(datetime(2026, 1, 6, 23, tzinfo=timezone.utc)):
            await mon.tick(src)  # type: ignore[arg-type]
        assert src.calls == calls and mon.view.market == "US market closed"

    asyncio.run(go())
    assert not (tmp_path / "r.json").exists()


def test_page_is_only_for_this_computer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TIINGO_API_KEY", "very-secret")
    mon = live.Monitor(load_settings(CONFIG), tmp_path / "r.json", 120)
    srv = live.make_server(mon, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        assert srv.server_address[0] == "127.0.0.1"
        page = opener.open(base + "/", timeout=5).read().decode()
        assert "very-secret" not in page and "Live paper account" in page
        assert json.loads(opener.open(base + "/live.json", timeout=5).read())["market"] == "Starting"
        for bad in (urllib.request.Request(base + "/.env"), urllib.request.Request(base + "/", headers={"Host": "evil.test"})):
            with pytest.raises(urllib.error.HTTPError):
                opener.open(bad, timeout=5)
    finally:
        srv.shutdown()
        srv.server_close()


def test_needs_a_key(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("TIINGO_API_KEY", "")
    assert live.main(["--no-browser"]) == 1 and "tiingo.com" in capsys.readouterr().err
