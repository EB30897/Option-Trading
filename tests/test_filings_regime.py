"""Filings agent (8-K item flags) and the VIX term-structure regime filter in the Risk Manager."""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
from pathlib import Path

import pytest

from agents.filings import FilingsAgent, classify
from agents.risk import RiskManagerAgent
from config.settings import Settings, load_settings
from core import clock
from core.schemas import AccountState, AgentMeta, AgentStatus, CommitteeState, FilingsReport, StrategyType, Verdict
from rag.edgar import Filing
from tests.test_agents import VOL, account, candidate, fundamental, sentiment

CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"


@pytest.fixture
def settings() -> Settings:
    s = load_settings(CONFIG)
    s.filings.enabled = True
    return s


def _filing(items: tuple[str, ...], days_ago: int = 2) -> Filing:
    return Filing(ticker="ACME", cik=1, form="8-K", filed=clock.today() - timedelta(days=days_ago),
                  accession="0000000001-26-000001", primary_document="x.htm", items=items)


class _Source:
    def __init__(self, filings: list[Filing]) -> None:
        self.f = filings

    async def filings(self, ticker: str, forms: tuple[str, ...] = ("8-K",), limit_per_form: int = 50,
                      since: date | None = None) -> list[Filing]:
        return [f for f in self.f if since is None or f.filed >= since]


def _run(settings: Settings, filings: list[Filing]) -> FilingsReport:
    state = CommitteeState(watchlist=["ACME"], account=AccountState(equity=1, start_of_day_equity=1, cash=1,
                                                                    buying_power=1))
    return asyncio.run(FilingsAgent(settings, _Source(filings)).run(state, "ACME"))


def test_classify_severity() -> None:
    assert classify(_filing(("2.02", "9.01"))).severity == "info"
    assert classify(_filing(("5.02",))).severity == "amber"
    assert classify(_filing(("4.02", "5.02"))).severity == "red"
    assert _filing(("4.02",)).url.endswith("/000000000126000001/x.htm")


def test_red_item_vetoes_and_amber_cuts_size(settings: Settings) -> None:
    risk = RiskManagerAgent(settings)
    red = _run(settings, [_filing(("4.02",))])
    assert red.red_flags and "Non-reliance" in red.red_flags[0]
    d = risk.evaluate(candidate(max_loss=100.0), account(), 15.0, fundamental(), sentiment(), VOL, filings=red)
    assert d.verdict is Verdict.VETOED and "filings_red_flags" in d.veto_reasons

    clean = _run(settings, [_filing(("2.02",))])
    amber = _run(settings, [_filing(("5.02",))])
    base = risk.evaluate(candidate(max_loss=100.0), account(), 15.0, fundamental(), sentiment(), VOL, filings=clean)
    cut = risk.evaluate(candidate(max_loss=100.0), account(), 15.0, fundamental(), sentiment(), VOL, filings=amber)
    assert base.verdict is Verdict.APPROVED and cut.verdict is Verdict.APPROVED
    assert cut.kelly_applied == pytest.approx(base.kelly_applied * settings.filings.amber_size_haircut)


def test_old_filings_outside_lookback_are_ignored(settings: Settings) -> None:
    assert _run(settings, [_filing(("4.02",), days_ago=settings.filings.lookback_days + 5)]).red_flags == []


def test_edgar_outage_fails_open_by_default_and_closed_when_configured(settings: Settings) -> None:
    errored = FilingsReport(meta=AgentMeta(agent="filings", status=AgentStatus.ERROR), ticker="ACME",
                            lookback_days=10, events=[], red_flags=[], amber_flags=[])
    risk = RiskManagerAgent(settings)
    assert risk.evaluate(candidate(), account(), 15.0, fundamental(), sentiment(), VOL,
                         filings=errored).verdict is Verdict.APPROVED
    settings.filings.fail_closed = True
    assert "filings_red_flags" in risk.evaluate(candidate(), account(), 15.0, fundamental(), sentiment(), VOL,
                                                filings=errored).veto_reasons


def test_backwardation_blocks_short_premium_only(settings: Settings) -> None:
    risk = RiskManagerAgent(settings)
    credit = candidate(strategy=StrategyType.BULL_PUT_CREDIT, debit=-120.0, max_loss=380.0)
    debit = candidate()
    # VIX 30 / VIX3M 25 = 1.2 -> backwardation (VIX kept under the 30 halt level)
    assert "vol_regime" in risk.evaluate(credit, account(), 29.0, fundamental(), sentiment(), VOL,
                                         vix3m=24.0).veto_reasons
    assert risk.evaluate(credit, account(), 18.0, fundamental(), sentiment(), VOL, vix3m=20.0).verdict \
        is Verdict.APPROVED  # contango
    assert risk.evaluate(debit, account(), 29.0, fundamental(), sentiment(), VOL, vix3m=24.0).verdict \
        is Verdict.APPROVED  # long premium unaffected
    skipped = risk.evaluate(credit, account(), 18.0, fundamental(), sentiment(), VOL, vix3m=None)
    assert skipped.verdict is Verdict.APPROVED
    assert any(c.name == "vol_regime" and "skipped" in c.detail for c in skipped.checks)
