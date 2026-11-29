from __future__ import annotations

import asyncio
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from backtest.calibration import Outcome, calibration_report, format_report, settle
from backtest.historical import HistoricalModelMarket
from backtest.replay import replay_audit
from backtest.walkforward import walk_forward
from config.settings import load_settings
from core import clock
from core.schemas import Bar
from data_feeds.factory import build_feeds
from data_feeds.synthetic import SyntheticMarket
from main import Committee, build_broker, chain_quote_source
from storage.audit import AuditStore
from tests.test_agents import candidate

CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"


def _bars(n: int = 320, seed: int = 0) -> list[Bar]:
    rng = np.random.default_rng(seed)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    d, out = date(2024, 1, 1), []
    while len(out) < n:
        if d.weekday() < 5:
            c = float(closes[len(out)])
            out.append(Bar(day=d, open=c, high=c * 1.01, low=c * 0.99, close=c, volume=1_000_000))
        d += timedelta(days=1)
    return out


def test_settle_hold_to_expiry() -> None:
    c = candidate()  # one long 200 call, net debit $300/unit
    assert settle(c, 210.0, date.today()).realized_pnl == pytest.approx(10.0 * 100 - 300)
    assert settle(c, 190.0, date.today()).realized_pnl == pytest.approx(-300)


def _outcomes(n: int, pop: float, ev_bias: float, seed: int = 0) -> list[Outcome]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        win = rng.random() < pop
        pnl = (200.0 if win else -100.0) + ev_bias
        out.append(Outcome(candidate_id=str(i), ticker="X", strategy="long_call", direction="bullish",
                           as_of=date(2024, 1, 1) + timedelta(days=i // 5), expiration=date(2024, 3, 1),
                           settle_price=1, predicted_pop=pop, market_pop=0.5, predicted_ev=pop * 200 - (1 - pop) * 100,
                           max_loss=100, net_debit=100, realized_pnl=pnl, quant_score=0.5))
    return out


def test_calibration_detects_well_calibrated_and_biased_models() -> None:
    good = calibration_report(_outcomes(2000, 0.6, 0.0))
    assert good.ev_error_ci95[0] < 0 < good.ev_error_ci95[1]  # unbiased: CI straddles 0
    assert good.brier_skill_vs_market > 0  # knows p=0.6 better than a 50% market
    biased = calibration_report(_outcomes(2000, 0.6, -40.0))
    assert biased.ev_error_ci95[1] < 0 and any("OVER-predicted" in v for v in biased.verdicts)
    assert "CALIBRATION" in format_report(biased)


def test_historical_market_is_point_in_time() -> None:
    bars = _bars()
    m = HistoricalModelMarket({"X": bars})
    d = bars[200].day

    async def go() -> None:
        with clock.frozen(datetime.combine(d, time(20), tzinfo=timezone.utc)):
            hist = await m.get_daily_bars("X", 10_000)
            assert hist[-1].day == d and all(b.day <= d for b in hist)
            assert (await m.get_quote("X")).last == bars[200].close
            exps = await m.get_expirations("X")
            assert exps and all(e > d for e in exps)
            chain = await m.get_option_chain("X", exps[3])
            assert chain.spot == bars[200].close and chain.contracts

    asyncio.run(go())
    assert m.settlement_price("X", bars[-1].day + timedelta(days=5)) is None  # beyond data
    assert m.settlement_price("X", bars[250].day) == bars[250].close


def test_walk_forward_smoke() -> None:
    s = load_settings(CONFIG)
    bars = _bars(320)
    market = HistoricalModelMarket({"X": bars}, risk_free_rate=s.risk_free_rate)
    outcomes = asyncio.run(walk_forward(s, market, ["X"], step_days=20, warmup_days=150, top_n=2))
    assert outcomes, "expected settled outcomes"
    assert all(o.expiration <= bars[-1].day and o.as_of < o.expiration for o in outcomes)
    rep = calibration_report(outcomes)
    assert rep.n == len(outcomes)


def test_replay_settles_past_candidates_from_the_audit_db(tmp_path: Path) -> None:
    async def go() -> None:
        s = load_settings(CONFIG)
        s.storage.sqlite_path = tmp_path / "audit.db"
        feeds = build_feeds(s)
        quotes = chain_quote_source(feeds.market)
        c = Committee(s, feeds, build_broker(s, quotes), AuditStore(s.storage.sqlite_path), quotes)
        state = await c.run_cycle(submit=False, tickers=["AAPL", "JPM"])
        n_scored = sum(len(ts.scored) for ts in state.tickers.values())
        assert n_scored > 0
        # Pretend 90 days have passed; settle against a market that has those closes.
        syn: SyntheticMarket = feeds.market  # type: ignore[assignment]
        later = datetime.now(timezone.utc) + timedelta(days=90)
        future: dict[str, list[Bar]] = {}
        for t in ("AAPL", "JPM"):
            hist = await syn.get_daily_bars(t, 30)
            last = hist[-1]
            extra = [Bar(day=last.day + timedelta(days=k), open=last.close, high=last.close, low=last.close,
                         close=last.close * 1.05, volume=1) for k in range(1, 91)]
            future[t] = hist + extra
        market = HistoricalModelMarket(future)
        with clock.frozen(later):
            outcomes = await replay_audit(c.audit, market, scope="all")
        assert len(outcomes) > 0
        rows = await c.audit._query("SELECT COUNT(*) FROM outcomes", ())
        assert rows[0][0] == len(outcomes)
        c.audit.close()
        await feeds.aclose()

    asyncio.run(go())


def test_clock_freeze_is_scoped() -> None:
    real = clock.now()
    with clock.frozen(datetime(2020, 1, 1, tzinfo=timezone.utc)):
        assert clock.today() == date(2020, 1, 1) and clock.is_frozen()
    assert not clock.is_frozen() and (clock.now() - real).total_seconds() < 5
    with pytest.raises(ValueError):
        with clock.frozen(datetime(2020, 1, 1)):
            pass
