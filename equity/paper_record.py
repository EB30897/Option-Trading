"""
Forward paper record: simulated trades on real prices, day by day, against an index fund.

    python -m equity.paper_record                         # process any new trading days
    python -m equity.paper_record --html data/paper.html  # and write the page

This cannot send orders to anyone: it only does arithmetic on published prices. Each run processes
every completed trading day since the last one with ``equity.engine`` (the same code as the
simulator), so a missed run loses nothing. Orders decided at one close fill at the next open.

A track record is only worth something if it can't be rewritten, so the rules, costs, stock list and
pass mark are frozen into the record when it starts. Changing config.yaml later does not alter it.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from config.settings import PaperRecordCfg, Settings, StocksCfg, load_settings
from core import clock
from core.schemas import Bar
from data_feeds.tiingo import EodBar
from equity.engine import Candidate, Costs, Engine, EngineState
from equity.signal_table import WINDOW, price_composite
from quant.equity_signals import OHLC

HISTORY_DAYS = 460  # calendar days fetched before the first unprocessed day (300+ sessions)


class PriceSource(Protocol):
    async def history(self, ticker: str, start: date) -> list[EodBar]: ...


class Benchmark(BaseModel):
    """The whole account put into one index fund on day one, dividends reinvested."""

    ticker: str
    units: float
    last: float
    curve: list[tuple[date, float]]


class Record(BaseModel):
    version: int = 1
    started: date
    rules: StocksCfg
    test: PaperRecordCfg
    costs: Costs
    state: EngineState
    benchmark: Benchmark
    updated_at: datetime
    problems: list[str] = []  # data problems on the latest run


class Check(BaseModel):
    name: str
    detail: str
    passed: bool | None  # None = not known yet


def _worst_drop(values: list[float]) -> float:
    peak, worst = values[0], 0.0
    for v in values:
        peak = max(peak, v)
        worst = min(worst, v / peak - 1)
    return worst


def pass_mark(rec: Record) -> tuple[str, list[Check]]:
    """The agreed pass mark. The result is only read once the test is long enough."""
    n_days, n_trades = max(len(rec.state.curve) - 1, 0), len(rec.state.trades)
    mine = [v for _, v in rec.state.curve]
    fund = [v for _, v in rec.benchmark.curve]
    start = rec.rules.starting_cash
    r_mine, r_fund = mine[-1] / start - 1, fund[-1] / start - 1
    long_enough = n_days >= rec.test.min_days and n_trades >= rec.test.min_trades
    ahead, calm = r_mine > r_fund, _worst_drop([start, *mine]) >= _worst_drop([start, *fund])
    checks = [
        Check(name="Long enough", detail=f"{n_days} of {rec.test.min_days} trading days, {n_trades} of "
              f"{rec.test.min_trades} closed trades", passed=True if long_enough else None),
        Check(name="Ahead of the index fund after costs", detail=f"{r_mine:+.1%} against {r_fund:+.1%}",
              passed=ahead if long_enough else None),
        Check(name="No deeper drop than the fund", detail=f"{_worst_drop([start, *mine]):.1%} against "
              f"{_worst_drop([start, *fund]):.1%}", passed=calm if long_enough else None),
    ]
    return ("Too early to judge" if not long_enough else "Passed" if ahead and calm else "Failed"), checks


def split_adjusted(bars: list[EodBar], upto: date) -> list[Bar]:
    """History as it looked on ``upto``: earlier prices divided by the splits since, up to that day."""
    out: list[Bar] = []
    f = 1.0
    for b in reversed([x for x in bars if x.day <= upto]):
        out.append(Bar(day=b.day, open=b.open / f, high=b.high / f, low=b.low / f, close=b.close / f,
                       volume=int(b.volume)))
        f *= b.split
    return out[::-1]


def apply_corporate_actions(state: EngineState, today: Mapping[str, EodBar]) -> None:
    """Splits and dividends for shares held overnight into ``today``, before anything trades."""
    for t, h in state.holdings.items():
        b = today.get(t)
        if b is None:
            continue
        if b.split != 1.0:
            exact = h.shares * b.split
            h.shares = int(exact + 1e-9)
            state.cash += (exact - h.shares) * b.open  # cash in lieu of a part share
            for f in ("entry", "stop", "highest_close", "atr", "risk0", "last"):
                setattr(h, f, getattr(h, f) / b.split)
            if h.target is not None:
                h.target /= b.split
        state.cash += h.shares * b.dividend
    for c in state.pending:
        if c.ticker in today:
            c.atr /= today[c.ticker].split


def closing_signals(cfg: StocksCfg, data: Mapping[str, list[EodBar]], day: date) -> list[Candidate]:
    out = []
    for t, bars in data.items():
        hist = split_adjusted(bars, day)[-WINDOW:]
        if not hist or hist[-1].day != day:
            continue
        got = price_composite(OHLC.from_bars(hist), cfg)
        if got:
            out.append(Candidate(ticker=t, score=round(got[0], 6), atr=got[1]))
    return out


def start_record(settings: Settings, bench: EodBar) -> Record:
    pr, cfg = settings.paper_record, settings.stocks
    if not pr.universe:
        raise ValueError("paper_record.universe is empty in the config")
    costs = Costs(commission=cfg.risk.commission_per_order, slippage_bps=pr.slippage_bps, fx_bps=pr.fx_bps)
    px = bench.close * (1 + costs.side)
    return Record(started=bench.day, rules=cfg.model_copy(deep=True), test=pr.model_copy(deep=True), costs=costs,
                  state=EngineState(cash=cfg.starting_cash), updated_at=clock.now(),
                  benchmark=Benchmark(ticker=pr.benchmark, units=(cfg.starting_cash - costs.commission) / px,
                                      last=bench.close, curve=[]))


def advance(rec: Record, data: Mapping[str, list[EodBar]], bench: list[EodBar], vix: Mapping[date, float]) -> int:
    """Process every day after the last one; returns how many. The benchmark's days are the calendar."""
    by_day = {t: {b.day: b for b in bs} for t, bs in data.items()}
    eng = Engine(rec.rules, rec.costs, rec.state)
    limit = rec.rules.risk.vix_halt_level
    done = 0
    for bb in bench:
        d = bb.day
        if d < rec.started or (rec.state.last_day is not None and d <= rec.state.last_day):
            continue
        today = {t: m[d] for t, m in by_day.items() if d in m}
        apply_corporate_actions(rec.state, today)
        recent = [v for k, v in sorted(vix.items()) if d - timedelta(days=7) <= k <= d]
        halt = limit is not None and (not recent or recent[-1] >= limit)  # unknown VIX: no new buys
        eng.step(d, {t: Bar(day=d, open=b.open, high=b.high, low=b.low, close=b.close, volume=int(b.volume))
                     for t, b in today.items()}, closing_signals(rec.rules, data, d), halt_buys=halt)
        bm = rec.benchmark
        if bm.curve:  # shares were held overnight
            bm.units *= bb.split * (1 + bb.dividend / bb.close)
        bm.last = bb.close
        bm.curve.append((d, round(bm.units * bb.close, 2)))
        done += 1
    return done


def completed_only(bars: list[EodBar], now: datetime) -> list[EodBar]:
    """Drop today's bar while the US session could still be open (it closes by 21:00 UTC all year)."""
    now = now.astimezone(timezone.utc)
    last_ok = now.date() if now.hour >= 22 else now.date() - timedelta(days=1)
    return [b for b in bars if b.day <= last_ok]


async def update(rec: Record | None, settings: Settings, source: PriceSource, vix: Mapping[date, float]) -> tuple[Record, int]:
    now = clock.now()
    test = rec.test if rec else settings.paper_record
    first = rec.state.last_day if rec and rec.state.last_day else now.date()
    since = first - timedelta(days=HISTORY_DAYS)
    bench = completed_only(await source.history(test.benchmark, since), now)
    if not bench:
        raise RuntimeError(f"no prices for the benchmark {test.benchmark}")
    if rec is None:
        rec = start_record(settings, bench[-1])
    sem = asyncio.Semaphore(4)
    problems: list[str] = []

    async def one(t: str) -> tuple[str, list[EodBar]]:
        async with sem:
            try:
                return t, completed_only(await source.history(t, since), now)
            except Exception as exc:  # noqa: BLE001 - one bad ticker must not stop the others
                problems.append(f"{t}: {exc}")
                return t, []

    data = dict(await asyncio.gather(*(one(t) for t in rec.test.universe)))
    newest = bench[-1].day
    stale = [t for t, bs in data.items() if not bs or bs[-1].day < newest]
    # A failed or late download must not look like a delisting: wait up to 10 days for a held stock.
    held = [t for t in rec.state.holdings
            if not data.get(t) or timedelta(0) < newest - data[t][-1].day < timedelta(days=10)]
    if held or len(stale) > len(data) // 4:
        raise RuntimeError(f"incomplete prices for {newest} ({', '.join(sorted(set(stale) | set(held)))}); "
                           + "nothing was recorded, the next run will catch up. " + "; ".join(problems[:3]))
    done = advance(rec, data, bench, vix)
    rec.problems = problems
    rec.updated_at = now
    return rec, done


def format_text(rec: Record) -> str:
    status, checks = pass_mark(rec)
    s = rec.state
    out = [f"PAPER RECORD since {rec.started}, up to {s.last_day}  (simulated trades, real prices)",
           f"  account ${s.equity:,.2f} (cash ${s.cash:,.2f}), index fund ${rec.benchmark.curve[-1][1]:,.2f}",
           f"  pass mark: {status}"]
    out += [f"    {'?' if c.passed is None else 'yes' if c.passed else 'NO'}  {c.name}: {c.detail}" for c in checks]
    out += [f"  holding {h.shares} {h.ticker} from {h.entry:.2f}, stop {h.stop:.2f}" for h in s.holdings.values()]
    out += [f"  next open: buy {c.ticker} (score {c.score:+.2f}), if there is room and cash" for c in s.pending]
    return "\n".join(out + [f"  data problem: {p}" for p in rec.problems])


def load(path: Path) -> Record | None:
    return Record.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None


def save(rec: Record, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(rec.model_dump_json(indent=1), encoding="utf-8")
    tmp.replace(path)


async def _run(settings: Settings, rec: Record | None) -> tuple[Record, int]:
    from data_feeds.tiingo import TiingoEod
    from research.public_data import fetch_fred

    source = TiingoEod((rec.test if rec else settings.paper_record).api_key_env)
    try:
        rows = await asyncio.to_thread(fetch_fred, ("VIXCLS",))
        return await update(rec, settings, source, {date.fromisoformat(d): v for d, v in rows["VIXCLS"]})
    finally:
        await source.aclose()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m equity.paper_record")
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "config.yaml")
    ap.add_argument("--record", type=Path, help="record file (default: data/paper_record.json)")
    ap.add_argument("--html", type=Path)
    ap.add_argument("--html-fragment", type=Path, help="the page without its outer HTML, for claude.ai")
    ap.add_argument("--no-save", action="store_true", help="show the result without changing the record")
    args = ap.parse_args(argv)
    settings = load_settings(args.config)  # also reads .env
    path = args.record or settings.storage.sqlite_path.parent / "paper_record.json"
    try:
        rec, done = asyncio.run(_run(settings, load(path)))
    except (RuntimeError, ValueError) as exc:
        print(f"paper record not updated: {exc}", file=sys.stderr)
        return 1
    if not args.no_save:
        save(rec, path)
    print(f"{done} new trading day(s)\n" + format_text(rec))
    from equity.sim_report import render_record

    for out, standalone in ((args.html, True), (args.html_fragment, False)):
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(render_record(rec, standalone), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
