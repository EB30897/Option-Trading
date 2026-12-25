"""
Walk-forward backtest of the stock strategy's price rules, without look-ahead.

The day-by-day rules live in ``equity.engine`` (signals at the close, fills at the next open,
exits checked against each day's bar). For many stocks, costs and odds, see ``equity.simulator``.

Only the price-based parts of the committee are tested (trend and volatility factors):
there is no point-in-time history of fundamentals or news. Results are compared with
buying and holding the same tickers in equal weights over the same period.

    python -m equity.backtest --tickers AAPL MSFT NVDA --days 750
    python -m equity.backtest --spx        # 10 years of the real S&P 500 (FRED), closes only
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from config.settings import Settings, load_settings
from core.schemas import Bar
from equity.engine import Costs, Engine, Trade
from equity.signal_table import build_signals


@dataclass
class BacktestResult:
    start: date
    end: date
    tickers: list[str]
    final_equity: float
    total_return: float
    cagr: float
    sharpe: float
    max_drawdown: float
    exposure: float  # average fraction of equity invested
    n_trades: int
    win_rate: float
    avg_r: float
    benchmark_return: float
    benchmark_cagr: float
    benchmark_max_drawdown: float
    benchmark_sharpe: float
    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[tuple[str, float]] = field(default_factory=list)


def _stats(curve: np.ndarray, days: int) -> tuple[float, float, float, float]:
    total = float(curve[-1] / curve[0] - 1)
    years = max(days / 252, 1e-9)
    cagr = float((curve[-1] / curve[0]) ** (1 / years) - 1) if curve[-1] > 0 else -1.0
    rets = np.diff(curve) / curve[:-1]
    sharpe = float(rets.mean() / rets.std(ddof=1) * math.sqrt(252)) if rets.size > 2 and rets.std() > 0 else 0.0
    peak = np.maximum.accumulate(curve)
    mdd = float((curve / peak - 1).min())
    return total, cagr, sharpe, mdd


def run_backtest(bars: dict[str, list[Bar]], settings: Settings, warmup: int | None = None) -> BacktestResult:
    """Run the engine over the days all tickers share, against equal-weight buy & hold of the same tickers."""
    cfg = settings.stocks
    warmup = warmup or max(cfg.signals.slow_ma, cfg.signals.momentum_lookback + 1) + 1
    tickers = sorted(bars)
    series = {t: sorted(bars[t], key=lambda b: b.day) for t in tickers}
    by_day = {t: {b.day: b for b in series[t]} for t in tickers}
    days = sorted(set.intersection(*(set(by_day[t]) for t in tickers)))
    if len(days) <= warmup + 2:
        raise ValueError(f"need more than {warmup + 2} common trading days, have {len(days)}")
    live = days[warmup:]
    signals = build_signals(series, cfg, since=live[0])
    eng = Engine(cfg, Costs(commission=cfg.risk.commission_per_order, slippage_bps=0.0))
    for d in live:
        eng.step(d, {t: by_day[t][d] for t in tickers}, signals.get(d, []))

    st = eng.state
    eq_arr = np.array([v for _, v in st.curve])
    total, cagr, sharpe, mdd = _stats(eq_arr, len(eq_arr))
    bench = np.mean([np.array([by_day[t][d].close for d in live]) / by_day[t][live[0]].close for t in tickers],
                    axis=0) * cfg.starting_cash
    b_total, b_cagr, b_sharpe, b_mdd = _stats(bench, len(bench))
    trades = st.trades
    return BacktestResult(
        start=live[0], end=live[-1], tickers=tickers, final_equity=round(float(eq_arr[-1]), 2),
        total_return=round(total, 4), cagr=round(cagr, 4), sharpe=round(sharpe, 2), max_drawdown=round(mdd, 4),
        exposure=round(float(np.mean(st.invested)), 3), n_trades=len(trades),
        win_rate=round(sum(t.pnl > 0 for t in trades) / len(trades), 3) if trades else 0.0,
        avg_r=round(float(np.mean([t.r_multiple for t in trades])), 3) if trades else 0.0,
        benchmark_return=round(b_total, 4), benchmark_cagr=round(b_cagr, 4), benchmark_max_drawdown=round(b_mdd, 4),
        benchmark_sharpe=round(b_sharpe, 2), trades=trades,
        equity_curve=[(d.isoformat(), v) for d, v in st.curve],
    )


def format_result(res: BacktestResult, label: str) -> str:
    def p(x: float) -> str:
        return f"{x:+.1%}"

    lines = [
        "=" * 78,
        f" STOCK STRATEGY BACKTEST  {label}",
        f" {res.start} to {res.end}  ({', '.join(res.tickers[:10])}{'...' if len(res.tickers) > 10 else ''})",
        "=" * 78,
        f" {'':<22}{'strategy':>14}{'buy & hold':>14}",
        f" {'total return':<22}{p(res.total_return):>14}{p(res.benchmark_return):>14}",
        f" {'annual return (CAGR)':<22}{p(res.cagr):>14}{p(res.benchmark_cagr):>14}",
        f" {'Sharpe ratio':<22}{res.sharpe:>14.2f}{res.benchmark_sharpe:>14.2f}",
        f" {'max drawdown':<22}{p(res.max_drawdown):>14}{p(res.benchmark_max_drawdown):>14}",
        "-" * 78,
        f" trades {res.n_trades}, win rate {res.win_rate:.0%}, average {res.avg_r:+.2f}R per trade, "
        f"invested {res.exposure:.0%} of the time on average",
    ]
    if res.trades:
        by_reason: dict[str, int] = {}
        for t in res.trades:
            by_reason[t.reason] = by_reason.get(t.reason, 0) + 1
        lines.append(" exits: " + ", ".join(f"{k} {v}" for k, v in sorted(by_reason.items(), key=lambda x: -x[1])))
    lines.append("=" * 78)
    return "\n".join(lines)


def spx_bars(settings: Settings) -> dict[str, list[Bar]]:
    """Real S&P 500 closes from the research DB (FRED); collected on demand."""
    from research.db import ResearchDB

    db = ResearchDB(settings.storage.sqlite_path.parent / "research.db")
    s = db.series("SP500")
    if s.empty:
        from research.public_data import collect_fred

        collect_fred(db, ("SP500",))
        s = db.series("SP500")
    db.close()
    # Scaled to fund-sized units (index / 10, roughly an S&P 500 ETF) so whole units fit a small account.
    return {"SPX": [Bar(day=d.date(), open=float(v) / 10, high=float(v) / 10, low=float(v) / 10, close=float(v) / 10,
                        volume=0) for d, v in s.items()]}


async def _provider_bars(settings: Settings, tickers: list[str], days: int) -> dict[str, list[Bar]]:
    if settings.providers.market_data == "synthetic":
        from data_feeds.synthetic import SyntheticMarket

        m = SyntheticMarket(seed=settings.providers.synthetic_seed, history_days=days)
        return {t: await m.get_daily_bars(t, days) for t in tickers}
    from data_feeds.factory import build_feeds

    feeds = build_feeds(settings)
    try:
        return {t: await feeds.market.get_daily_bars(t, days) for t in tickers}
    finally:
        await feeds.aclose()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m equity.backtest")
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "config.yaml")
    ap.add_argument("--tickers", nargs="+", type=str.upper)
    ap.add_argument("--days", type=int, default=750)
    ap.add_argument("--spx", action="store_true", help="real S&P 500 history from FRED (closes only)")
    ap.add_argument("--json", type=Path, help="write the full result (trades, equity curve) as JSON")
    ap.add_argument("--stop-atr", type=float, help="override stocks.risk.stop_atr_multiple")
    ap.add_argument("--trail-atr", type=float, help="override stocks.risk.trailing_atr_multiple")
    ap.add_argument("--target-r", type=float, help="override stocks.risk.take_profit_r (0 = no target)")
    ap.add_argument("--max-hold", type=int, help="override stocks.risk.max_hold_days")
    args = ap.parse_args(argv)
    settings = load_settings(args.config)
    rk = settings.stocks.risk
    if args.stop_atr is not None:
        rk.stop_atr_multiple = args.stop_atr
    if args.trail_atr is not None:
        rk.trailing_atr_multiple = args.trail_atr
    if args.target_r is not None:
        rk.take_profit_r = args.target_r or None
    if args.max_hold is not None:
        rk.max_hold_days = args.max_hold
    if args.spx:
        # One asset: the 20% per-stock cap (a diversification rule) would just cap exposure,
        # so it is lifted; the 1%-risk rule still sizes every trade.
        settings.stocks.risk.max_position_pct = 1.0
        bars = spx_bars(settings)
        label = ("S&P 500, REAL data (FRED closes in ETF-sized units; stops checked on closes; "
                 "per-stock 20% cap lifted for a single asset)")
    else:
        tickers = args.tickers or settings.watchlist
        bars = asyncio.run(_provider_bars(settings, tickers, args.days))
        label = f"{len(tickers)} stocks, {settings.providers.market_data} data"
        if settings.providers.market_data == "synthetic":
            label += " (SIMULATED prices: tests the mechanics, not the edge)"
    try:
        res = run_backtest(bars, settings)
    except ValueError as exc:
        print(f"backtest not possible: {exc}", file=sys.stderr)
        return 1
    print(format_result(res, label))
    if args.json:
        payload = {**vars(res), "trades": [t.model_dump(mode="json") for t in res.trades]}
        args.json.write_text(json.dumps(payload, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
