"""Stock mode: signals, sizing (cash account), exits, risk, broker, plan, backtest, reports."""

from __future__ import annotations

import asyncio
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from config.settings import Settings, StockRiskCfg, StockSignalCfg, load_settings
from core import clock
from core.equity_schemas import EquityCandidate, EquityOrder, StockAccount, StockPosition
from core.schemas import AgentMeta, AgentStatus, Bar, FairValueBias, FilingsReport, FundamentalReport
from equity.backtest import run_backtest
from equity.broker import StockPaperBroker
from equity.exits import exit_reason, ratchet
from equity.risk import EquityRiskManager
from quant.equity_signals import OHLC, atr, compute_signals, position_size, trade_levels, trend_score

CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
TODAY = date(2026, 6, 1)


@pytest.fixture
def settings() -> Settings:
    s = load_settings(CONFIG)
    s.filings.enabled = True
    return s


def bars_from(closes: np.ndarray, spread: float = 0.01, start: date = date(2024, 1, 1)) -> list[Bar]:
    out, d = [], start
    for c in closes:
        while d.weekday() >= 5:
            d += timedelta(days=1)
        out.append(Bar(day=d, open=float(c), high=float(c) * (1 + spread), low=float(c) * (1 - spread), close=float(c),
                       volume=1))
        d += timedelta(days=1)
    return out


# ---- signals and levels -----------------------------------------------------------------


def test_atr_known_value() -> None:
    x = OHLC(open=np.full(20, 10.0), high=np.full(20, 11.0), low=np.full(20, 9.0), close=np.full(20, 10.0))
    assert atr(x, 14) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        atr(OHLC.from_closes(np.full(20, 10.0)), 14)  # flat series


def test_signals_uptrend_and_skip_month_momentum() -> None:
    c = np.linspace(50, 100, 300)
    s = compute_signals(OHLC.from_closes(c), StockSignalCfg())
    assert s.uptrend and s.close == pytest.approx(100)
    assert s.momentum_12_1 == pytest.approx(c[-22] / c[-253] - 1)  # excludes the latest month
    assert trend_score(s) > 0.3
    down = compute_signals(OHLC.from_closes(c[::-1].copy()), StockSignalCfg())
    assert not down.uptrend and trend_score(down) < 0
    with pytest.raises(ValueError):
        compute_signals(OHLC.from_closes(c[:100]), StockSignalCfg())


def test_levels_and_cash_account_sizing() -> None:
    stop, target = trade_levels(100.0, 2.0, 2.5, 3.0)
    assert (stop, target) == (95.0, 115.0)
    assert trade_levels(100.0, 2.0, 2.5, None)[1] is None
    # 1% of 10k = $100 risk / $5 per share = 20 shares; 20% cap = 20 shares; cash plenty
    assert position_size(10_000, 10_000, 100, 95, 0.01, 0.20, 0.05, 1.0)[0] == 20
    # tighter cap binds
    assert position_size(10_000, 10_000, 100, 95, 0.01, 0.10, 0.05, 1.0) == (10, "max position size")
    # cash binds: $1,000 cash minus 5% reserve of 10k equity leaves $499
    assert position_size(10_000, 1_000, 100, 95, 0.01, 0.20, 0.05, 1.0) == (4, "available cash")
    # unaffordable: zero shares, never borrows
    assert position_size(10_000, 400, 1_000, 950, 0.01, 0.20, 0.05, 1.0)[0] == 0


def test_trailing_stop_only_rises_and_exit_rules() -> None:
    cfg = StockRiskCfg(trailing_atr_multiple=3.0, max_hold_days=60)
    p = StockPosition(ticker="X", shares=10, entry_price=100, stop=95, target=115, highest_close=100, atr_at_entry=2,
                      opened_at=datetime(2026, 5, 1, tzinfo=timezone.utc))
    ratchet(p, 110, cfg)
    assert p.stop == 104 and p.highest_close == 110  # 110 - 3 x 2
    ratchet(p, 103, cfg)
    assert p.stop == 104  # never moves down
    assert "trailing stop" in (exit_reason(p, 103.5, date(2026, 5, 10), cfg) or "")
    assert "take-profit" in (exit_reason(p, 116, date(2026, 5, 10), cfg) or "")
    assert "time stop" in (exit_reason(p, 108, date(2026, 7, 5), cfg) or "")
    assert exit_reason(p, 108, date(2026, 5, 10), cfg) is None


# ---- risk ---------------------------------------------------------------------------------


def cand(entry: float = 100, stop: float = 95, ticker: str = "AAPL") -> EquityCandidate:
    s = compute_signals(OHLC.from_closes(np.linspace(50, entry, 300)), StockSignalCfg())
    return EquityCandidate(ticker=ticker, entry=entry, stop=stop, target=115, risk_per_share=entry - stop, signals=s,
                           trend_score=0.6, justification=[])


def acct(cash: float = 10_000, equity: float = 10_000, sod: float = 10_000,
         positions: list[StockPosition] | None = None) -> StockAccount:
    return StockAccount(cash=cash, equity=equity, start_of_day_equity=sod, positions=positions or [])


def fund(days_to_earnings: int | None = 30, status: AgentStatus = AgentStatus.OK) -> FundamentalReport:
    return FundamentalReport(meta=AgentMeta(agent="f", status=status), ticker="AAPL", health_score=60,
                             fair_value_bias=FairValueBias.FAIR, sub_scores={}, earnings_in_window=False,
                             next_earnings_date=TODAY + timedelta(days=days_to_earnings) if days_to_earnings is not None
                             else None, window_days=60, directional_bias=0.2)


def filings(red: list[str] | None = None, amber: list[str] | None = None) -> FilingsReport:
    return FilingsReport(meta=AgentMeta(agent="filings"), ticker="AAPL", lookback_days=10, events=[],
                         red_flags=red or [], amber_flags=amber or [])


def test_risk_approves_and_sizes(settings: Settings) -> None:
    d = EquityRiskManager(settings).evaluate(cand(), acct(), 15.0, fund(), filings(), TODAY)
    assert d.verdict == "APPROVED" and d.shares == 20 and d.capital_at_risk == pytest.approx(100)


@pytest.mark.parametrize("kwargs,reason", [
    ({"fundamental": "earnings2"}, "earnings_soon"),
    ({"fundamental": "unknown"}, "earnings_soon"),
    ({"filings": "red"}, "filings_red_flags"),
    ({"vix": 40.0}, "vix_level"),
    ({"account": "drawdown"}, "daily_drawdown"),
    ({"account": "held"}, "already_held"),
    ({"account": "broke"}, "position_size"),
])
def test_risk_vetoes(settings: Settings, kwargs: dict[str, object], reason: str) -> None:
    f = {"earnings2": fund(2), "unknown": fund(status=AgentStatus.ERROR)}.get(str(kwargs.get("fundamental")), fund())
    fl = filings(red=["4.02 Non-reliance"]) if kwargs.get("filings") == "red" else filings()
    held = StockPosition(ticker="AAPL", shares=1, entry_price=90, stop=85, target=None, highest_close=90, atr_at_entry=2)
    a = {"drawdown": acct(equity=9_500, sod=10_000), "held": acct(positions=[held]),
         "broke": acct(cash=400)}.get(str(kwargs.get("account")), acct())
    vix = float(kwargs.get("vix", 15.0))  # type: ignore[arg-type]
    d = EquityRiskManager(settings).evaluate(cand(), a, vix, f, fl, TODAY)
    assert d.verdict == "VETOED" and reason in d.veto_reasons and d.shares == 0


def test_amber_filing_halves_risk(settings: Settings) -> None:
    base = EquityRiskManager(settings).evaluate(cand(), acct(), 15.0, fund(), filings(), TODAY)
    cut = EquityRiskManager(settings).evaluate(cand(), acct(), 15.0, fund(), filings(amber=["5.02 x"]), TODAY)
    assert cut.shares == base.shares // 2


# ---- broker -------------------------------------------------------------------------------


def test_broker_cash_only_fills_and_pnl(tmp_path: Path) -> None:
    async def go() -> None:
        with clock.frozen(datetime(2026, 6, 1, 15, tzinfo=timezone.utc)):
            b = StockPaperBroker(tmp_path / "l.json", 1_000, commission=1.0)
            above = await b.buy(EquityOrder(ticker="X", side="buy", shares=5, limit_price=100), 101, 95, 115, 2)
            assert above.status.value == "rejected" and "not chased" in above.message
            broke = await b.buy(EquityOrder(ticker="X", side="buy", shares=50, limit_price=100), 99, 95, 115, 2)
            assert broke.status.value == "rejected" and "no margin" in broke.message
            ok = await b.buy(EquityOrder(ticker="X", side="buy", shares=5, limit_price=100), 99.5, 95, 115, 2)
            assert ok.status.value == "filled" and b.data.cash == pytest.approx(1_000 - 497.5 - 1)
            pos = b.open_positions()[0]
            res = await b.sell(pos, 110, "take-profit")
            assert pos.realized_pnl == pytest.approx((110 - 99.5) * 5 - 2) and "P&L" in res.message
            reloaded = StockPaperBroker(tmp_path / "l.json", 1_000, commission=1.0)
            assert reloaded.data.positions[0].status == "closed"  # persisted

    asyncio.run(go())


# ---- backtest -----------------------------------------------------------------------------


def _trend_series(n: int = 700, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 50 * np.exp(np.cumsum(0.0006 + rng.normal(0, 0.012, n)))


def test_backtest_runs_and_reports(settings: Settings) -> None:
    res = run_backtest({"A": bars_from(_trend_series()), "B": bars_from(_trend_series(seed=1))}, settings)
    assert res.n_trades > 0 and res.end > res.start and math.isfinite(res.sharpe)
    assert all(t.exit_day >= t.entry_day for t in res.trades)
    assert 0 <= res.exposure <= 1 and res.final_equity > 0


def test_backtest_has_no_look_ahead(settings: Settings) -> None:
    base = _trend_series()
    a = run_backtest({"A": bars_from(base)}, settings)
    cut = 500
    changed = base.copy()
    changed[cut:] *= np.linspace(1, 0.3, len(base) - cut)  # crash the future
    b = run_backtest({"A": bars_from(changed)}, settings)
    cutoff = bars_from(base)[cut - 1].day
    before_a = [(t.entry_day, t.entry, t.shares) for t in a.trades if t.entry_day < cutoff]
    before_b = [(t.entry_day, t.entry, t.shares) for t in b.trades if t.entry_day < cutoff]
    assert before_a == before_b  # decisions before the change are identical


def test_gap_through_stop_exits_at_open(settings: Settings) -> None:
    c = np.linspace(50, 100, 400)
    bars = bars_from(c)
    i = 380
    b = bars[i]
    bars[i] = Bar(day=b.day, open=b.close * 0.8, high=b.close * 0.8, low=b.close * 0.79, close=b.close * 0.8, volume=1)
    res = run_backtest({"A": bars}, settings)
    gap = [t for t in res.trades if t.exit_day == b.day]
    assert gap and gap[0].reason == "gap through stop" and gap[0].exit == pytest.approx(b.close * 0.8)
