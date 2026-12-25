"""Portfolio engine, simulator, real-data cleaning, and the forward paper record. All offline."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pytest

from config.settings import Settings, StocksCfg, load_settings
from core import clock
from core.schemas import Bar
from data_feeds.tiingo import EodBar, TiingoEod
from equity.engine import Candidate, Costs, Engine
from equity.paper_record import advance, completed_only, load, pass_mark, save, split_adjusted, start_record, update
from equity.real_data import Membership, adjust_distributions, clean_bars, parse_sp500_5y
from equity.signal_table import WINDOW, price_composite, ticker_signals
from equity.sim_report import render_record, render_simulation
from equity.simulator import bootstrap, equal_weight_curve, simulate, stats, verdict
from quant.equity_signals import OHLC

CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
FREE = Costs(commission=0, slippage_bps=0)


def weekdays(n: int, start: date = date(2024, 1, 1)) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def bar(d: date, o: float, h: float | None = None, lo: float | None = None, c: float | None = None) -> Bar:
    c = o if c is None else c
    return Bar(day=d, open=o, high=h or max(o, c), low=lo or min(o, c), close=c, volume=1)


def walk(n: int, seed: int, drift: float = 0.0007, vol: float = 0.012) -> list[Bar]:
    rng = np.random.default_rng(seed)
    px = 50 * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    return [bar(d, float(p), float(p) * 1.01, float(p) * 0.99) for d, p in zip(weekdays(n), px)]


# ---- engine --------------------------------------------------------------------------------


def test_orders_fill_next_open_with_costs_and_cash_reconciles() -> None:
    d = weekdays(4)
    e = Engine(StocksCfg(), Costs(commission=1, slippage_bps=5, fx_bps=25))
    e.step(d[0], {"A": bar(d[0], 100)}, [Candidate(ticker="A", score=1, atr=2)])
    assert not e.state.holdings and e.state.cash == 10_000  # nothing happens on the signal day
    e.step(d[1], {"A": bar(d[1], 102)}, [])
    h = e.state.holdings["A"]
    assert h.entry == pytest.approx(102 * 1.003) and h.stop == 97.0 and h.shares * h.entry <= 2_000
    e.step(d[2], {"A": bar(d[2], 90)}, [])  # gaps far below the stop: sold at the open, not at the stop
    t = e.state.trades[0]
    assert t.reason == "gap through stop" and t.exit == pytest.approx(90 * 0.997)
    assert e.state.cash == pytest.approx(10_000 + t.pnl, abs=0.01)


def test_best_score_first_and_daily_limit() -> None:
    d = weekdays(2)
    names = ["A", "B", "C", "D", "E"]
    e = Engine(StocksCfg(), FREE)
    bars = {t: bar(d[0], 100) for t in names}
    e.step(d[0], bars, [Candidate(ticker=t, score=i / 10, atr=2) for i, t in enumerate(names)])
    e.step(d[1], {t: bar(d[1], 100) for t in names}, [])
    assert set(e.state.holdings) == {"E", "D", "C"}  # highest scores, three a day


def test_stop_assumed_before_target_and_never_borrows() -> None:
    d = weekdays(3)
    e = Engine(StocksCfg(), FREE)
    e.step(d[0], {"A": bar(d[0], 100)}, [Candidate(ticker="A", score=1, atr=2)])
    e.step(d[1], {"A": bar(d[1], 100)}, [])
    e.step(d[2], {"A": bar(d[2], 100, h=200, lo=50)}, [])
    assert e.state.trades[0].reason == "stop" and e.state.trades[0].exit == 95
    assert e.state.cash >= 0
    with pytest.raises(ValueError, match="already processed"):
        e.step(d[2], {}, [])


def test_vanished_stock_is_closed_at_last_price_and_halt_queues_nothing() -> None:
    d = weekdays(9)
    e = Engine(StocksCfg(), FREE)
    e.step(d[0], {"A": bar(d[0], 100)}, [Candidate(ticker="A", score=1, atr=2)])
    e.step(d[1], {"A": bar(d[1], 100, c=101)}, [])
    for x in d[2:7]:
        e.step(x, {}, [])
    assert e.state.trades[0].reason == "delisted or no data" and e.state.trades[0].exit == 101
    e.step(d[7], {"A": bar(d[7], 100)}, [Candidate(ticker="A", score=1, atr=2)], halt_buys=True)
    assert e.state.pending == []


# ---- signals and simulator -----------------------------------------------------------------


def test_signal_table_matches_the_live_calculation() -> None:
    cfg, bars = StocksCfg(), walk(420, 3)
    table = ticker_signals("A", bars, cfg)
    assert table
    for i in range(260, 420, 7):
        direct = price_composite(OHLC.from_bars(bars[max(0, i - WINDOW + 1):i + 1]), cfg)
        got = table.get(bars[i].day)
        assert (direct is None) == (got is None)
        if direct and got:
            assert got.score == pytest.approx(direct[0], abs=1e-6) and got.atr == pytest.approx(direct[1])


def test_simulation_respects_membership_and_reports(tmp_path: Path) -> None:
    settings = load_settings(CONFIG)
    bars = {f"T{i}": walk(420, i) for i in range(12)}
    banned_until = bars["T0"][330].day
    seen: list[tuple[str, date]] = []

    def member(t: str, d: date) -> bool:
        ok = t != "T0" or d >= banned_until
        if ok and t == "T0":
            seen.append((t, d))
        return ok

    r = simulate(bars, settings.stocks, Costs(), "test <stocks>", "all of them", member=member, random_runs=3,
                 notes=["a note"])
    assert all(d >= banned_until for _, d in seen)
    assert r.n_trades > 0 and 0 <= r.exposure <= 1 and len(r.random_cagrs) == 3 and len(r.outcomes) == 3
    assert r.no_cost_cagr >= r.fx_cagr
    assert "luck" in verdict(r.model_copy(update={"strategy": r.benchmark.model_copy(update={"cagr": 9.0}), "lead_t": 0.5}))
    page = render_simulation([r], settings, Costs())
    assert page.startswith("<!doctype html>") and "test <stocks>" not in page and "est &lt;stocks&gt;" in page


def test_equal_weight_benchmark_and_bootstrap() -> None:
    d = weekdays(3)
    by = {d[0]: {"A": bar(d[0], 10), "B": bar(d[0], 10)}, d[1]: {"A": bar(d[1], 20), "B": bar(d[1], 10)},
          d[2]: {"A": bar(d[2], 20)}}  # B vanishes: kept at its last price
    assert equal_weight_curve(d, by, lambda t, x: True, 100).tolist() == [100, 150, 150]
    curve = 100 * np.cumprod(1 + np.random.default_rng(1).normal(0.0005, 0.01, 600))
    o = bootstrap(curve, curve, 1.0, paths=400)
    assert o.p5 < o.p50 < o.p95 and o.p50 == o.bench_p50 and o.prob_beat_benchmark == 0
    assert stats(np.array([100.0, 50.0, 75.0])).max_drawdown == -0.5


# ---- data cleaning -------------------------------------------------------------------------


def test_cleaning_removes_misprints_but_keeps_real_moves() -> None:
    d = weekdays(4)
    spike = [bar(d[0], 100), bar(d[1], 60), bar(d[2], 101), bar(d[3], 102)]
    assert [b.close for b in clean_bars(spike)] == [100, 101, 102]
    crash = [bar(d[0], 100), bar(d[1], 60), bar(d[2], 61), bar(d[3], 62)]
    assert len(clean_bars(crash)) == 4
    assert clean_bars([Bar(day=d[0], open=18, high=34, low=33, close=33.5, volume=1)])[0].open == 33


def test_spin_off_is_not_a_loss_and_csv_parses() -> None:
    d = weekdays(2)
    out = adjust_distributions("A", [bar(d[0], 100), bar(d[1], 60, c=63)], [("A", d[1].isoformat())])
    assert out[0].close == 60 and out[1].close == 63
    got = parse_sp500_5y("date,open,high,low,close,volume,Name\n2013-02-08,1,2,1,2,5,Q\n2013-02-11,,2,1,2,5,Q\n")
    assert len(got["Q"]) == 1


def test_membership_intervals_end_is_exclusive() -> None:
    m = Membership.parse("ticker,company,start_date,end_date\nX,X Co,2015-01-02,2016-01-04\nX,X Co,2018-01-02,\n")
    assert m.contains("X", date(2015, 1, 2)) and not m.contains("X", date(2016, 1, 4))
    assert m.contains("X", date(2020, 1, 1)) and not m.contains("Y", date(2020, 1, 1))
    assert m.ever_between(date(2016, 6, 1), date(2017, 1, 1)) == set()


# ---- forward paper record ------------------------------------------------------------------


def eod(bars: list[Bar]) -> list[EodBar]:
    return [EodBar(day=b.day, open=b.open, high=b.high, low=b.low, close=b.close, volume=1) for b in bars]


@pytest.fixture
def paper() -> Settings:
    s = load_settings(CONFIG)
    s.paper_record.universe = [f"T{i}" for i in range(6)]
    return s


def test_record_in_pieces_equals_one_go_and_is_frozen(paper: Settings, tmp_path: Path) -> None:
    data = {f"T{i}": eod(walk(420, i)) for i in range(6)}
    bench = eod(walk(420, 99))
    vix = {b.day: 15.0 for b in bench}
    whole, parts = start_record(paper, bench[300]), start_record(paper, bench[300])
    assert advance(whole, data, bench, vix) == 120
    for cut in (310, 311, 360, 420):
        advance(parts, {t: b[:cut] for t, b in data.items()}, bench[:cut], vix)
        save(parts, tmp_path / "r.json")
        parts = load(tmp_path / "r.json") or parts
        paper.stocks.risk.max_positions = 1  # later config edits must not touch the record
    assert whole.state.trades and parts.state.curve == whole.state.curve and parts.state.trades == whole.state.trades
    assert advance(parts, data, bench, vix) == 0  # running again changes nothing
    assert parts.rules.risk.max_positions == 8
    html = render_record(whole)
    assert "No real money" in html and "Too early to judge" in html


def test_split_and_dividend_leave_value_unchanged(paper: Settings) -> None:
    d = weekdays(4)
    rec = start_record(paper, EodBar(day=d[0], open=100, high=100, low=100, close=100))
    rec.costs = FREE
    b = [EodBar(day=x, open=100, high=100, low=100, close=100) for x in d]
    e = Engine(rec.rules, FREE, rec.state)
    e.step(d[0], {}, [Candidate(ticker="T0", score=1, atr=2)])
    rec.benchmark.curve.append((d[0], 10_000))
    b1 = EodBar(day=d[1], open=100, high=100, low=100, close=100)
    b2 = EodBar(day=d[2], open=24.75, high=25, low=24.5, close=24.75, split=4, dividend=0.25)
    advance(rec, {"T0": [b1, b2]}, b[:3], {x: 15.0 for x in d})
    h = rec.state.holdings["T0"]
    assert h.shares == 80 and h.stop == pytest.approx(23.75) and rec.state.equity == pytest.approx(10_000)
    assert [x.close for x in split_adjusted([b1, b2], d[2])] == [25, 24.75]
    assert split_adjusted([b1, b2], d[1])[0].close == 100  # a later split is not visible yet


def test_unknown_or_high_vix_stops_buying(paper: Settings) -> None:
    data = {f"T{i}": eod(walk(420, i)) for i in range(6)}
    bench = eod(walk(420, 99))
    for vix in ({}, {b.day: 50.0 for b in bench}):
        rec = start_record(paper, bench[300])
        advance(rec, data, bench, vix)
        assert not rec.state.trades and not rec.state.holdings


def test_pass_mark_waits_then_judges(paper: Settings) -> None:
    rec = start_record(paper, EodBar(day=date(2026, 1, 5), open=1, high=1, low=1, close=1))
    advance(rec, {}, [EodBar(day=date(2026, 1, 5), open=1, high=1, low=1, close=1)], {})
    assert pass_mark(rec)[0] == "Too early to judge"
    rec.test.min_days, rec.test.min_trades = 0, 0
    rec.state.curve = [(date(2026, 1, 5), 10_000), (date(2026, 1, 6), 11_000)]
    rec.benchmark.curve = [(date(2026, 1, 5), 10_000), (date(2026, 1, 6), 10_500)]
    assert pass_mark(rec)[0] == "Passed"
    rec.benchmark.curve[-1] = (date(2026, 1, 6), 12_000)
    assert pass_mark(rec)[0] == "Failed"


def test_unfinished_day_is_ignored() -> None:
    bars = [EodBar(day=date(2026, 1, x), open=1, high=1, low=1, close=1) for x in (5, 6)]
    assert len(completed_only(bars, datetime(2026, 1, 6, 18, tzinfo=timezone.utc))) == 1
    assert len(completed_only(bars, datetime(2026, 1, 6, 23, tzinfo=timezone.utc))) == 2


def test_missing_price_for_a_holding_records_nothing(paper: Settings) -> None:
    bars = {f"T{i}": eod(walk(420, i)) for i in range(6)} | {"SPY": eod(walk(420, 99))}

    class Source:
        def __init__(self, down: set[str], upto: int) -> None:
            self.down, self.upto = down, upto

        async def history(self, ticker: str, start: date) -> list[EodBar]:
            if ticker in self.down:
                raise RuntimeError("timeout")
            return bars[ticker][:self.upto]

    vix = {b.day: 15.0 for b in bars["SPY"]}
    with clock.frozen(datetime(2027, 1, 1, tzinfo=timezone.utc)):
        rec, n = asyncio.run(update(None, paper, Source(set(), 300), vix))
        assert n == 1
        for upto in range(301, 330):
            rec, _ = asyncio.run(update(rec, paper, Source(set(), upto), vix))
            if rec.state.holdings:
                break
        before = rec.model_dump_json()
        with pytest.raises(RuntimeError, match="nothing was recorded"):
            asyncio.run(update(rec, paper, Source(set(rec.state.holdings), upto + 1), vix))
        assert rec.model_dump_json() == before


def test_tiingo_request_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="not set"):
        TiingoEod()
    monkeypatch.setenv("TIINGO_API_KEY", "k")

    def answer(req: httpx.Request) -> httpx.Response:
        assert req.headers["Authorization"] == "Token k" and "k" not in req.url.query.decode().split("=")
        if "BAD" in req.url.path:
            return httpx.Response(429)
        assert req.url.path == "/tiingo/daily/BRK-B/prices"
        return httpx.Response(200, json=[{"date": "2026-01-05T00:00:00.000Z", "open": 1, "high": 2, "low": 1, "close": 2,
                                          "volume": 5, "divCash": 0.1, "splitFactor": 2.0}])

    async def go() -> None:
        t = TiingoEod(transport=httpx.MockTransport(answer))
        got = await t.history("BRK.B", date(2026, 1, 1))
        assert got[0].split == 2 and got[0].dividend == 0.1 and got[0].day == date(2026, 1, 5)
        with pytest.raises(RuntimeError, match="limit"):
            await t.history("BAD", date(2026, 1, 1))
        await t.aclose()

    asyncio.run(go())
