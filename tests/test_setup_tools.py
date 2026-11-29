"""The .env loader, the setup checker, and live mode surviving a stream that cannot connect."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

import check_setup
from config.settings import load_settings
from core.envfile import load_env_file, parse_env
from core.schemas import Quote
from data_feeds.factory import build_feeds
from main import Committee, build_broker, chain_quote_source
from storage.audit import AuditStore

CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"


def test_parse_env_formats() -> None:
    text = """
# comment
TRADIER_API_KEY=abc123
export FINNHUB_API_KEY = "with spaces "
SEC_USER_AGENT='Jane Smith jane@example.com'
EMPTY=
PLAIN=value # trailing comment
not a line
"""
    env = parse_env(text)
    assert env["TRADIER_API_KEY"] == "abc123"
    assert env["FINNHUB_API_KEY"] == "with spaces "
    assert env["SEC_USER_AGENT"] == "Jane Smith jane@example.com"
    assert env["EMPTY"] == "" and env["PLAIN"] == "value"
    assert "not a line" not in env


def test_env_file_never_overrides_real_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / ".env"
    f.write_text("OC_TEST_A=from_file\nOC_TEST_B=from_file\n", encoding="utf-8")
    monkeypatch.setenv("OC_TEST_A", "from_terminal")
    monkeypatch.delenv("OC_TEST_B", raising=False)
    loaded = load_env_file(f)
    assert os.environ["OC_TEST_A"] == "from_terminal" and os.environ["OC_TEST_B"] == "from_file"
    assert loaded == ["OC_TEST_B"]
    monkeypatch.delenv("OC_TEST_B")
    assert load_env_file(tmp_path / "missing.env") == []


def test_check_setup_passes_with_default_synthetic_config(capsys: pytest.CaptureFixture[str]) -> None:
    check_setup.results.clear()
    assert check_setup.main(["--config", str(CONFIG)]) == 0
    out = capsys.readouterr().out
    assert "SYNTHETIC" in out and "no orders" in out


def test_live_mode_falls_back_when_the_stream_cannot_connect(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    async def go() -> None:
        s = load_settings(CONFIG)
        s.storage.sqlite_path = tmp_path / "audit.db"
        s.watchlist = ["AAPL"]
        s.live.monitor_every_s = 0.05
        s.live.reevaluate_every_s = 3600
        feeds = build_feeds(s)

        async def broken_stream(symbols: list[str]) -> AsyncIterator[Quote]:
            raise PermissionError("401 Unauthorized: sandbox token cannot stream")
            yield  # pragma: no cover

        feeds.market.stream_quotes = broken_stream  # type: ignore[method-assign]
        quotes = chain_quote_source(feeds.market)
        c = Committee(s, feeds, build_broker(s, quotes), AuditStore(s.storage.sqlite_path), quotes)
        monitor_calls = 0
        original = c.monitor_positions

        async def counting_monitor() -> list:  # type: ignore[type-arg]
            nonlocal monitor_calls
            monitor_calls += 1
            return await original()

        c.monitor_positions = counting_monitor  # type: ignore[method-assign]
        task = asyncio.create_task(c.live(submit=False))
        for _ in range(100):  # until the first plan has printed (or 10s)
            await asyncio.sleep(0.1)
            if c.last_spot:
                break
        await asyncio.sleep(0.5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert monitor_calls >= 3  # snapshot monitoring kept running after the stream failed
        c.audit.close()
        await feeds.aclose()

    asyncio.run(go())
    out = capsys.readouterr().out
    assert "live price stream unavailable" in out and "DAILY TRADE PLAN" in out
