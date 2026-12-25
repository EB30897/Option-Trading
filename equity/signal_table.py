"""
Buy signals for every ticker and day, computed once and reused across simulation runs.

Each signal uses only bars up to and including its own day, through the same
``compute_signals`` / ``trend_score`` functions as the live agent. A fast vectorised pre-check of the
trend and momentum rules skips days that cannot qualify.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np

from config.settings import StocksCfg
from core.schemas import Bar
from equity.engine import Candidate
from quant.equity_signals import OHLC, compute_signals, trend_score, volatility_score

WINDOW = 300  # bars of history per signal, as fetched by the live agent


def price_composite(x: OHLC, cfg: StocksCfg) -> tuple[float, float] | None:
    """(composite, ATR) from price factors alone, or None if the buy rules are not met."""
    try:
        s = compute_signals(x, cfg.signals)
    except ValueError:
        return None
    if (cfg.require_uptrend and not s.uptrend) or s.momentum_12_1 <= cfg.min_momentum:
        return None
    wt, wv = cfg.weights.get("trend", 0.0), cfg.weights.get("volatility", 0.0)
    comp = (trend_score(s) * wt + volatility_score(s) * wv) / ((wt + wv) or 1.0)
    return (comp, s.atr) if comp >= cfg.min_composite else None


def ticker_signals(ticker: str, bars: Sequence[Bar], cfg: StocksCfg, since: date | None = None) -> dict[date, Candidate]:
    x = OHLC.from_bars(bars)
    c, sg = x.close, cfg.signals
    need = max(sg.slow_ma, sg.momentum_lookback + 1, sg.atr_period + 1)
    out: dict[date, Candidate] = {}
    if c.size < need:
        return out
    cum = np.concatenate([[0.0], np.cumsum(c)])
    for i in range(need - 1, c.size):
        if since is not None and bars[i].day < since:
            continue
        slow = (cum[i + 1] - cum[i + 1 - sg.slow_ma]) / sg.slow_ma
        fast = (cum[i + 1] - cum[i + 1 - sg.fast_ma]) / sg.fast_ma
        # Loose by 1e-9 so rounding can never drop a day that the exact rules would accept.
        if cfg.require_uptrend and not (c[i] > slow * (1 - 1e-9) and fast > slow * (1 - 1e-9)):
            continue
        lo = max(0, i - WINDOW + 1)
        got = price_composite(OHLC(x.open[lo:i + 1], x.high[lo:i + 1], x.low[lo:i + 1], c[lo:i + 1]), cfg)
        if got is not None:
            out[bars[i].day] = Candidate(ticker=ticker, score=round(got[0], 6), atr=got[1])
    return out


def _job(a: tuple[str, Sequence[Bar], StocksCfg, date | None]) -> tuple[str, dict[date, Candidate]]:
    return a[0], ticker_signals(*a)


def build_signals(bars: dict[str, list[Bar]], cfg: StocksCfg, since: date | None = None,
                  workers: int = 1) -> dict[date, list[Candidate]]:
    """day -> buy candidates at that day's close."""
    jobs = [(t, bars[t], cfg, since) for t in sorted(bars)]
    table: dict[date, list[Candidate]] = {}
    if workers > 1 and len(jobs) > 8:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_job, jobs, chunksize=8))
    else:
        results = [_job(j) for j in jobs]
    for _, sigs in results:
        for d, cand in sigs.items():
            table.setdefault(d, []).append(cand)
    return table
