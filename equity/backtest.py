"""
Walk-forward backtest of the stock strategy's price rules, without look-ahead.

Each day t:
  1. Open positions are checked against day t's bar: a gap below the stop exits at the
     open; otherwise a low through the stop exits at the stop; a high through the target
     exits at the target (the stop is assumed first if both are touched: conservative).
     Then the trailing stop ratchets up from the close, and the time stop applies.
  2. Signals are computed from bars up to and including day t's close.
  3. New buys fill at day t+1's OPEN with the same sizing rules as live (1% risk,
     20% position cap, cash only), plus commission.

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
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from config.settings import Settings, load_settings
from core.equity_schemas import StockPosition
from core.schemas import Bar
from equity.exits import ratchet
from quant.equity_signals import OHLC, compute_signals, position_size, trade_levels, trend_score, volatility_score


@dataclass
class Trade:
    ticker: str
    entry_day: date
    entry: float
    exit_day: date
    exit: float
    shares: int
    reason: str
    pnl: float  # net of commissions
    r_multiple: float  # pnl / initial risk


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
    cfg, r = settings.stocks, settings.stocks.risk
    sig_cfg = cfg.signals
    warmup = warmup or max(sig_cfg.slow_ma, sig_cfg.momentum_lookback + 1) + 1
    tickers = sorted(bars)
    days = sorted(set.intersection(*(set(b.day for b in bars[t]) for t in tickers)))
    by_day = {t: {b.day: b for b in bars[t]} for t in tickers}
    idx = {t: {b.day: i for i, b in enumerate(sorted(bars[t], key=lambda x: x.day))} for t in tickers}
    series = {t: sorted(bars[t], key=lambda x: x.day) for t in tickers}
    if len(days) <= warmup + 2:
        raise ValueError(f"need more than {warmup + 2} common trading days, have {len(days)}")

    cash = cfg.starting_cash
    positions: dict[str, tuple[StockPosition, float]] = {}  # ticker -> (position, initial risk per share)
    pending: list[tuple[str, float, float, float | None, float]] = []  # (ticker, risk_pct, ref, target_r, atr)
    trades: list[Trade] = []
    curve: list[tuple[str, float]] = []
    invested: list[float] = []

    def equity_at(d: date) -> float:
        return cash + sum(p.shares * by_day[t][d].close for t, (p, _) in positions.items())

    for k, d in enumerate(days[warmup:], start=warmup):
        # 1. fill yesterday's signals at today's open
        for t, risk_pct, _ref, target_r, a in pending:
            if t in positions or len(positions) >= r.max_positions:
                continue
            o = by_day[t][d].open
            try:
                stop, target = trade_levels(o, a, r.stop_atr_multiple, target_r)
            except ValueError:
                continue
            eq = equity_at(d)
            shares, _ = position_size(eq, cash, o, stop, risk_pct, r.max_position_pct, r.cash_reserve_pct,
                                      r.commission_per_order)
            if shares < 1:
                continue
            cash -= shares * o + r.commission_per_order
            pos = StockPosition(ticker=t, shares=shares, entry_price=o, entry_fees=r.commission_per_order, stop=stop,
                                target=target, highest_close=o, atr_at_entry=a,
                                opened_at=datetime.combine(d, datetime.min.time(), tzinfo=timezone.utc))
            positions[t] = (pos, o - stop)
        pending = []

        # 2. exits on today's bar
        for t in list(positions):
            pos, risk0 = positions[t]
            b = by_day[t][d]
            px, why = None, None
            if b.open <= pos.stop:
                px, why = b.open, "gap through stop"
            elif b.low <= pos.stop:
                px, why = pos.stop, "stop"
            elif pos.target is not None and b.open >= pos.target:
                px, why = b.open, "gap through target"
            elif pos.target is not None and b.high >= pos.target:
                px, why = pos.target, "target"
            elif (d - pos.opened_at.date()).days >= r.max_hold_days:
                px, why = b.close, "time stop"
            if px is not None:
                cash += px * pos.shares - r.commission_per_order
                pnl = (px - pos.entry_price) * pos.shares - pos.entry_fees - r.commission_per_order
                trades.append(Trade(t, pos.opened_at.date(), pos.entry_price, d, px, pos.shares, why or "",
                                    round(pnl, 2), round(pnl / (risk0 * pos.shares), 3) if risk0 > 0 else 0.0))
                del positions[t]
            else:
                ratchet(pos, b.close, r)

        # 3. today's signals -> tomorrow's orders (price factors only)
        if k + 1 < len(days):
            for t in tickers:
                if t in positions:
                    continue
                i = idx[t][d]
                hist = series[t][max(0, i - 299):i + 1]
                try:
                    s = compute_signals(OHLC.from_bars(hist), sig_cfg)
                except ValueError:
                    continue
                if (cfg.require_uptrend and not s.uptrend) or s.momentum_12_1 <= cfg.min_momentum:
                    continue
                w = cfg.weights
                wt = w.get("trend", 0) + w.get("volatility", 0)
                comp = (trend_score(s) * w.get("trend", 0) + volatility_score(s) * w.get("volatility", 0)) / (wt or 1)
                if comp >= cfg.min_composite:
                    pending.append((t, r.risk_per_trade_pct, s.close, r.take_profit_r, s.atr))
            pending.sort(key=lambda x: -x[1])
            pending = pending[: r.max_trades_per_day]

        eq = equity_at(d)
        curve.append((d.isoformat(), round(eq, 2)))
        invested.append(1 - cash / eq if eq > 0 else 0.0)

    eq_arr = np.array([v for _, v in curve])
    total, cagr, sharpe, mdd = _stats(eq_arr, len(eq_arr))
    start, end = days[warmup], days[-1]
    bench = np.mean([np.array([by_day[t][d].close for d in days[warmup:]]) / by_day[t][start].close for t in tickers],
                    axis=0) * cfg.starting_cash
    b_total, b_cagr, b_sharpe, b_mdd = _stats(bench, len(bench))
    wins = [tr for tr in trades if tr.pnl > 0]
    return BacktestResult(
        start=start, end=end, tickers=tickers, final_equity=round(float(eq_arr[-1]), 2), total_return=round(total, 4),
        cagr=round(cagr, 4), sharpe=round(sharpe, 2), max_drawdown=round(mdd, 4),
        exposure=round(float(np.mean(invested)), 3), n_trades=len(trades),
        win_rate=round(len(wins) / len(trades), 3) if trades else 0.0,
        avg_r=round(float(np.mean([tr.r_multiple for tr in trades])), 3) if trades else 0.0,
        benchmark_return=round(b_total, 4), benchmark_cagr=round(b_cagr, 4), benchmark_max_drawdown=round(b_mdd, 4),
        benchmark_sharpe=round(b_sharpe, 2), trades=trades, equity_curve=curve,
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
        args.json.write_text(json.dumps(asdict(res), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
