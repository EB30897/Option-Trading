"""
Simulator: how would the stock method have done, and what range of results should you expect?

    python -m equity.simulator                      # real S&P 500 stocks, 2014-2018
    python -m equity.simulator --index NASDAQCOM    # one index since 1971, crashes included
    python -m equity.simulator --html report.html

It replays the exact rules in config.yaml through ``equity.engine`` and answers five questions:
  1. Did it beat simply holding the same stocks (or index)?
  2. Did it beat a "lazy mix": that same benchmark, held at the strategy's average share of the
     account, with the rest in cash? This removes the effect of just being invested less.
  3. Did the stock PICKING help? The same exits and sizing are run on randomly chosen index members.
  4. Could it be luck? The test is repeated from many start days, and the daily lead over the
     benchmark is compared with its own noise (a t-statistic; about 2 is the usual minimum).
  5. What could the next years look like? A block bootstrap resamples real stretches of days.
     It assumes the future resembles the test period, so read it as a spread, not a forecast.

Rules come from the config as they stand; nothing is tuned here. Not simulated: the fundamentals,
news and SEC-filing agents (no point-in-time history), dividends, interest on cash, and tax.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from config.settings import Settings, StocksCfg, load_settings
from core.schemas import Bar
from equity.engine import Candidate, Costs, Engine, EngineState
from equity.signal_table import build_signals

FloatArr = NDArray[np.float64]
INDEX_NAMES = {"NASDAQCOM": "Nasdaq Composite", "SP500": "S&P 500"}
START_SHIFTS, START_SHIFT = 15, 4  # repeat from 15 later start days, 4 sessions apart


class Stats(BaseModel):
    total: float
    cagr: float
    vol: float
    sharpe: float
    max_drawdown: float


class Outcomes(BaseModel):
    """Bootstrap results for one horizon."""

    years: float
    p5: float
    p50: float
    p95: float
    bench_p50: float
    prob_loss: float
    prob_beat_benchmark: float
    prob_drawdown_20: float


class YearRow(BaseModel):
    year: int
    strategy: float
    benchmark: float


class SimResult(BaseModel):
    label: str
    benchmark_label: str
    start: date
    end: date
    n_tickers: int
    starting_cash: float
    strategy: Stats
    benchmark: Stats
    lazy_mix: Stats
    exposure: float
    n_trades: int
    win_rate: float
    avg_r: float
    costs_paid: float
    exits: dict[str, int]
    years: list[YearRow]
    no_cost_cagr: float
    fx_cagr: float  # with a 0.25% currency charge on every buy and sell
    lead_t: float  # t-statistic of the daily return difference to the benchmark
    shift_leads: list[float]  # yearly lead over the benchmark when starting on other days
    random_cagrs: list[float]  # same rules on randomly picked members
    outcomes: list[Outcomes]
    days: list[date]
    strategy_curve: list[float]
    benchmark_curve: list[float]
    mix_curve: list[float]
    notes: list[str]


def stats(curve: FloatArr) -> Stats:
    rets = np.diff(curve) / curve[:-1]
    years = max(rets.size / 252, 1e-9)
    sd = float(rets.std(ddof=1)) if rets.size > 1 else 0.0
    return Stats(total=float(curve[-1] / curve[0] - 1),
                 cagr=float((curve[-1] / curve[0]) ** (1 / years) - 1) if curve[-1] > 0 else -1.0,
                 vol=sd * math.sqrt(252), sharpe=float(rets.mean() / sd * math.sqrt(252)) if sd > 0 else 0.0,
                 max_drawdown=float((curve / np.maximum.accumulate(curve) - 1).min()))


def run_portfolio(cfg: StocksCfg, costs: Costs, days: Sequence[date], by_day: Mapping[date, Mapping[str, Bar]],
                  candidates: Callable[[date], Sequence[Candidate]],
                  vix: Mapping[date, float] | None = None) -> EngineState:
    eng = Engine(cfg, costs)
    limit = cfg.risk.vix_halt_level
    for d in days:
        halt = vix is not None and limit is not None and vix.get(d, 0.0) >= limit
        eng.step(d, by_day[d], candidates(d), halt_buys=halt)
    return eng.state


def equal_weight_curve(days: Sequence[date], by_day: Mapping[date, Mapping[str, Bar]],
                       member: Callable[[str, date], bool], start_value: float) -> FloatArr:
    """Buy equal amounts of every index member, re-balanced on the first trading day of each month."""
    value, out = start_value, [start_value]
    units: dict[str, float] = {}
    last: dict[str, float] = {}

    def rebalance(d: date) -> None:
        nonlocal units
        names = [t for t in by_day[d] if member(t, d)]
        units = {t: value / len(names) / by_day[d][t].close for t in names} if names else {}

    last.update({t: b.close for t, b in by_day[days[0]].items()})
    rebalance(days[0])
    for prev, d in zip(days, days[1:]):
        last.update({t: b.close for t, b in by_day[d].items()})
        if units:
            value = sum(u * last[t] for t, u in units.items())
        out.append(value)
        if d.month != prev.month:
            rebalance(d)
    return np.array(out)


def wilder_atr(bars: Sequence[Bar], period: int) -> dict[date, float]:
    out: dict[date, float] = {}
    a = 0.0
    acc: list[float] = []
    for p, b in zip(bars, bars[1:]):
        tr = max(b.high - b.low, abs(b.high - p.close), abs(b.low - p.close))
        if len(acc) < period:
            acc.append(tr)
            a = sum(acc) / len(acc)
        else:
            a = (a * (period - 1) + tr) / period
        if len(acc) == period and a > 0:
            out[b.day] = a
    return out


def bootstrap(strategy: FloatArr, bench: FloatArr, years: float, paths: int = 5000, block: int = 21,
              seed: int = 7) -> Outcomes:
    """Stationary block bootstrap of PAIRED daily returns, so good and bad markets hit both sides together."""
    rs, rb = np.diff(strategy) / strategy[:-1], np.diff(bench) / bench[:-1]
    n, h = rs.size, int(round(years * 252))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=paths)
    ws, wb, peak = np.ones(paths), np.ones(paths), np.ones(paths)
    worst = np.zeros(paths)
    for _ in range(h):
        ws *= 1 + rs[idx]
        wb *= 1 + rb[idx]
        np.maximum(peak, ws, out=peak)
        np.minimum(worst, ws / peak - 1, out=worst)
        jump = rng.random(paths) < 1 / block
        idx = np.where(jump, rng.integers(0, n, size=paths), (idx + 1) % n)
    q = np.quantile(ws, [0.05, 0.5, 0.95]) - 1
    return Outcomes(years=years, p5=float(q[0]), p50=float(q[1]), p95=float(q[2]), bench_p50=float(np.median(wb) - 1),
                    prob_loss=float((ws < 1).mean()), prob_beat_benchmark=float((ws > wb).mean()),
                    prob_drawdown_20=float((worst <= -0.20).mean()))


def simulate(bars: dict[str, list[Bar]], cfg: StocksCfg, costs: Costs, label: str, benchmark_label: str,
             member: Callable[[str, date], bool] = lambda t, d: True, vix: Mapping[date, float] | None = None,
             random_runs: int = 30, workers: int = 1, notes: Sequence[str] = ()) -> SimResult:
    by_day: dict[date, dict[str, Bar]] = {}
    for t, bs in bars.items():
        for b in bs:
            by_day.setdefault(b.day, {})[t] = b
    calendar = sorted(by_day)
    warmup = max(cfg.signals.slow_ma, cfg.signals.momentum_lookback + 1) + 1
    if len(calendar) <= warmup + 21:
        raise ValueError(f"need more than {warmup + 21} trading days, have {len(calendar)}")
    days = calendar[warmup:]
    signals = build_signals(bars, cfg, since=days[0], workers=workers)

    def picks(d: date) -> list[Candidate]:
        return [c for c in signals.get(d, []) if member(c.ticker, d)]

    st = run_portfolio(cfg, costs, days, by_day, picks, vix)
    curve = np.array([v for _, v in st.curve])
    bench = equal_weight_curve(days, by_day, member, cfg.starting_cash)
    exposure = float(np.mean(st.invested))
    mix = cfg.starting_cash * np.concatenate([[1.0], np.cumprod(1 + exposure * np.diff(bench) / bench[:-1])])

    def cagr_with(c: Costs) -> float:
        return stats(np.array([v for _, v in run_portfolio(cfg, c, days, by_day, picks, vix).curve])).cagr

    rand: list[float] = []
    if random_runs and len(bars) > cfg.risk.max_positions:
        atrs = {t: wilder_atr(bs, cfg.signals.atr_period) for t, bs in bars.items()}
        pool = {d: [Candidate(ticker=t, score=0.0, atr=atrs[t][d]) for t in sorted(by_day[d])
                    if d in atrs[t] and member(t, d)] for d in days}
        for k in range(random_runs):
            rng = random.Random(k)

            def any_member(d: date, rng: random.Random = rng) -> list[Candidate]:
                chosen = rng.sample(pool[d], min(12, len(pool[d])))
                return [c.model_copy(update={"score": rng.random()}) for c in chosen]

            rs = run_portfolio(cfg, costs, days, by_day, any_member, vix)
            rand.append(stats(np.array([v for _, v in rs.curve])).cagr)

    diff = np.diff(curve) / curve[:-1] - np.diff(bench) / bench[:-1]
    lead_t = float(diff.mean() / diff.std(ddof=1) * math.sqrt(diff.size)) if diff.std() > 0 else 0.0
    leads = []
    for shift in range(START_SHIFT, START_SHIFTS * START_SHIFT + 1, START_SHIFT):
        if len(days) - shift < 252:
            break
        later = days[shift:]
        alt = run_portfolio(cfg, costs, later, by_day, picks, vix)
        leads.append(stats(np.array([v for _, v in alt.curve])).cagr
                     - stats(equal_weight_curve(later, by_day, member, cfg.starting_cash)).cagr)

    exits: dict[str, int] = {}
    for tr in st.trades:
        exits[tr.reason] = exits.get(tr.reason, 0) + 1
    side = costs.side
    paid = sum((tr.entry / (1 + side) + tr.exit / (1 - side)) * side * tr.shares + 2 * costs.commission
               for tr in st.trades)
    rows = []
    for y in sorted({d.year for d in days}):
        ix = [i for i, d in enumerate(days) if d.year == y]
        i0, i1 = max(ix[0] - 1, 0), ix[-1]
        rows.append(YearRow(year=y, strategy=float(curve[i1] / curve[i0] - 1), benchmark=float(bench[i1] / bench[i0] - 1)))
    n = len(st.trades)
    return SimResult(
        label=label, benchmark_label=benchmark_label, start=days[0], end=days[-1], n_tickers=len(bars),
        starting_cash=cfg.starting_cash, strategy=stats(curve), benchmark=stats(bench), lazy_mix=stats(mix),
        exposure=exposure, n_trades=n, win_rate=sum(t.pnl > 0 for t in st.trades) / n if n else 0.0,
        avg_r=float(np.mean([t.r_multiple for t in st.trades])) if n else 0.0, costs_paid=round(paid, 2),
        exits=dict(sorted(exits.items(), key=lambda x: -x[1])), years=rows,
        no_cost_cagr=cagr_with(Costs(commission=0, slippage_bps=0)),
        fx_cagr=cagr_with(costs.model_copy(update={"fx_bps": 25.0})), lead_t=lead_t,
        shift_leads=sorted(leads), random_cagrs=sorted(rand),
        outcomes=[bootstrap(curve, bench, y) for y in (1.0, 3.0, 5.0)], days=days,
        strategy_curve=[round(float(v), 2) for v in curve], benchmark_curve=[round(float(v), 2) for v in bench],
        mix_curve=[round(float(v), 2) for v in mix], notes=list(notes))


def verdict(r: SimResult) -> str:
    beat = r.strategy.cagr > r.benchmark.cagr
    fair = r.strategy.cagr > r.lazy_mix.cagr
    if beat and fair and r.lead_t >= 2:
        return "The method beat simply holding, by more than chance alone would usually explain."
    if beat and fair:
        return "The method beat simply holding in this test, but the lead is small enough to be luck."
    if fair:
        return ("The method made less than simply holding, but more than a lazy mix with the same average amount "
                "invested.")
    if beat:
        return "The method beat simply holding, but only by being more heavily invested."
    return ("The method made less than simply holding, and less than a lazy mix with the same average amount "
            "invested. This test shows no edge.")


def chance(x: float) -> str:
    """A bootstrap can't prove that something never or always happens."""
    return "under 1%" if x < 0.01 else "over 99%" if x > 0.99 else f"{x:.0%}"


def skill_rank(r: SimResult) -> float | None:
    """Share of random-pick runs that the real picks beat."""
    return sum(r.strategy.cagr > x for x in r.random_cagrs) / len(r.random_cagrs) if r.random_cagrs else None


def format_text(r: SimResult) -> str:
    def p(x: float) -> str:
        return f"{x:+.1%}"

    cols = (("strategy", r.strategy), ("buy & hold", r.benchmark), ("lazy mix", r.lazy_mix))
    out = ["=" * 78, f" SIMULATION  {r.label}", f" {r.start} to {r.end}, ${r.starting_cash:,.0f} start", "=" * 78,
           f" {'':<24}" + "".join(f"{n:>16}" for n, _ in cols)]
    for name, f in (("return per year", "cagr"), ("total return", "total"), ("worst drop", "max_drawdown")):
        out.append(f" {name:<24}" + "".join(f"{p(getattr(s, f)):>16}" for _, s in cols))
    out.append(f" {'return per unit of risk':<24}" + "".join(f"{s.sharpe:>16.2f}" for _, s in cols))
    out += ["-" * 78, f" {verdict(r)}", "-" * 78,
            f" {r.n_trades} trades, {r.win_rate:.0%} winners, {r.avg_r:+.2f}R average, {r.exposure:.0%} invested on "
            f"average, ${r.costs_paid:,.0f} in costs",
            f" per year with no costs {p(r.no_cost_cagr)}; with a 0.25% currency charge each way {p(r.fx_cagr)}",
            " exits: " + ", ".join(f"{k} {v}" for k, v in r.exits.items())]
    k = skill_rank(r)
    if k is not None:
        out.append(f" stock picking: beat {k:.0%} of {len(r.random_cagrs)} random-pick runs "
                   f"(random median {p(float(np.median(r.random_cagrs)))} a year)")
    if r.shift_leads:
        out.append(f" luck check: lead over holding from {len(r.shift_leads)} other start days {p(r.shift_leads[0])} to "
                   f"{p(r.shift_leads[-1])} a year; t-statistic {r.lead_t:.1f} (about 2 needed)")
    out.append(" by year: " + ", ".join(f"{y.year} {p(y.strategy)} vs {p(y.benchmark)}" for y in r.years[-12:]))
    out.append(" if the future looks like this period:")
    for o in r.outcomes:
        out.append(f"   {o.years:.0f}y: {p(o.p5)} to {p(o.p95)}, middle {p(o.p50)} (holding {p(o.bench_p50)}); "
                   f"chance of a loss {chance(o.prob_loss)}, of beating holding {chance(o.prob_beat_benchmark)}")
    out += [" notes:"] + [f"   - {n}" for n in r.notes] + ["=" * 78]
    return "\n".join(out)


def _vix() -> dict[date, float]:
    from research.public_data import fetch_fred

    return {date.fromisoformat(d): v for d, v in fetch_fred(("VIXCLS",))["VIXCLS"]}


def simulate_sp500(settings: Settings, costs: Costs, random_runs: int, workers: int) -> SimResult:
    from equity.real_data import load_membership, load_sp500_5y

    cache = settings.storage.sqlite_path.parent / "market"
    bars, mem = load_sp500_5y(cache), load_membership(cache)
    first, last = min(b[0].day for b in bars.values()), max(b[-1].day for b in bars.values())
    ever = mem.ever_between(first, last)
    missing = len(ever - set(bars))
    return simulate(bars, settings.stocks, costs, "real S&P 500 stocks, bought only while in the index",
                    "equal amounts of every index member", member=mem.contains, vix=_vix(), random_runs=random_runs,
                    workers=workers, notes=[
                        f"{missing} of the {len(ever)} stocks in the index during this period are missing from the free "
                        "dataset, mostly ones that were bought out or dropped. That probably flatters both sides, "
                        "and not necessarily equally.",
                        "The period was mostly a rising market, with no crash on the scale of 2008 or 2020.",
                        "Dividends, interest on cash and tax are left out on all sides. The fundamentals, news and "
                        "SEC-filing checks are not simulated."])


def simulate_index(settings: Settings, series: str, costs: Costs) -> SimResult:
    from equity.real_data import load_fred_index

    cfg = settings.stocks.model_copy(deep=True)
    cfg.risk.max_position_pct = 1.0  # one asset: the per-stock diversification cap does not apply
    raw = load_fred_index(series, 1.0)
    bars = {series: [Bar(day=b.day, open=b.close / 100, high=b.close / 100, low=b.close / 100, close=b.close / 100,
                         volume=0) for b in raw]}
    return simulate(bars, cfg, costs, f"{INDEX_NAMES.get(series, series)} index, real closes", "the index itself", vix=_vix(), random_runs=0,
                    notes=["Closing levels only, so entries and stops happen at closing prices.",
                           "An index is not a stock: this tests the timing rules through several crashes, not stock "
                           "picking. The per-stock 20% cap is lifted because there is only one thing to buy.",
                           "Dividends, interest on cash and tax are left out on all sides."])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m equity.simulator")
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "config.yaml")
    ap.add_argument("--index", action="append", help="simulate one FRED index instead, e.g. NASDAQCOM or SP500")
    ap.add_argument("--both", action="store_true", help="the stocks AND the Nasdaq since 1971, in one report")
    ap.add_argument("--slippage-bps", type=float, default=5.0)
    ap.add_argument("--fx-bps", type=float, default=0.0, help="currency charge per buy or sell (25 = 0.25%%)")
    ap.add_argument("--random-runs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    ap.add_argument("--html", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    settings = load_settings(args.config)
    costs = Costs(commission=settings.stocks.risk.commission_per_order, slippage_bps=args.slippage_bps,
                  fx_bps=args.fx_bps)
    results = []
    try:
        if args.both or not args.index:
            results.append(simulate_sp500(settings, costs, args.random_runs, args.workers))
        for s in args.index or (["NASDAQCOM"] if args.both else []):
            results.append(simulate_index(settings, s, costs))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"simulation not possible: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - download errors from the HTTP client
        import httpx

        if not isinstance(exc, httpx.HTTPError):
            raise
        print(f"could not download the price data: {exc!r}", file=sys.stderr)
        return 1
    print("\n\n".join(format_text(r) for r in results))
    if args.json:
        args.json.write_text(json.dumps([r.model_dump(mode="json") for r in results]), encoding="utf-8")
    if args.html:
        from equity.sim_report import render_simulation

        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render_simulation(results, settings, costs), encoding="utf-8")
        print(f"wrote {args.html}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
