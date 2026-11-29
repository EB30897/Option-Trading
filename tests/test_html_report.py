"""HTML / Markdown run reports: content, escaping of untrusted text, and the CLI flag."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from config.settings import load_settings
from core.schemas import AgentMeta, CommitteeState, FilingsReport
from data_feeds.factory import build_feeds
from main import Committee, build_broker, chain_quote_source
from reporting.html_report import render_html, render_markdown
from storage.audit import AuditStore

CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[CommitteeState, object]:
    tmp = tmp_path_factory.mktemp("rep")
    s = load_settings(CONFIG)
    s.storage.sqlite_path = tmp / "audit.db"

    async def go() -> CommitteeState:
        feeds = build_feeds(s)
        quotes = chain_quote_source(feeds.market)
        c = Committee(s, feeds, build_broker(s, quotes), AuditStore(s.storage.sqlite_path), quotes)
        st = await c.run_cycle(submit=False, tickers=["NVDA", "TSLA", "JPM", "MSFT"])
        await feeds.aclose()
        c.audit.close()
        return st

    return asyncio.run(go()), s


def test_html_has_trades_agents_and_synthetic_banner(run: tuple[CommitteeState, object]) -> None:
    state, s = run
    page = render_html(state, s)  # type: ignore[arg-type]
    assert page.startswith("<!doctype html>") and "SYNTHETIC" in page
    assert state.plan is not None
    for e in state.plan.entries:
        assert e.scored.candidate.ticker in page
        assert e.scored.candidate.legs[0].occ_symbol in page
    for t in state.tickers:
        assert f"<b>{t}</b>" in page
    assert "http://" not in page and "https://" not in page and "<script" not in page  # fully self-contained


def test_untrusted_text_is_escaped(run: tuple[CommitteeState, object]) -> None:
    state, s = run
    evil = '<script>alert("x")</script><img src=x onerror=alert(1)>'
    st = state.model_copy(deep=True)
    t = next(iter(st.tickers))
    st.tickers[t].filings = FilingsReport(meta=AgentMeta(agent="filings"), ticker=t, lookback_days=10, events=[],
                                          red_flags=[evil], amber_flags=[])
    assert st.plan is not None
    st.plan.rationale.append(evil)
    page = render_html(st, s)  # type: ignore[arg-type]
    assert "<script>" not in page and "<img" not in page
    assert "&lt;script&gt;" in page


def test_fragment_mode_for_hosted_pages(run: tuple[CommitteeState, object]) -> None:
    state, s = run
    frag = render_html(state, s, standalone=False)  # type: ignore[arg-type]
    assert frag.startswith("<title>Options Committee Daily Plan</title>")
    assert "<html" not in frag and "<body" not in frag and "<!doctype" not in frag.lower()
    assert 'name="claude:viewport-fit-sides"' in frag and "max(16px,env(safe-area-inset-left" in frag
    assert ':root[data-theme="dark"]' in frag and ':root:not([data-theme="light"])' in frag
    full = render_html(state, s)  # type: ignore[arg-type]
    assert "<title>Options Committee Daily Plan</title>" in full  # same stable title, no date


def test_markdown_summary(run: tuple[CommitteeState, object]) -> None:
    state, s = run
    md = render_markdown(state, s)  # type: ignore[arg-type]
    assert md.startswith("## Daily trade plan") and "Synthetic market data" in md
    assert state.plan is not None
    if state.plan.entries:
        assert "| # | Ticker |" in md
    else:
        assert "No trade" in md
