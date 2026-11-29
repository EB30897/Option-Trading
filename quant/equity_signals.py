"""
Stock signals and trade levels, as pure functions shared by the live agent and the backtest.

Definitions are the standard textbook ones, fixed in advance rather than tuned:
* Trend filter: close above the 200-day simple moving average and the 50-day above
  the 200-day (a classic "golden cross" regime filter).
* 12-1 momentum: return from ~12 months ago to ~1 month ago. Skipping the latest month
  avoids the well-documented short-term reversal effect.
* ATR (Wilder, 14 days): the typical daily range, used for stop distance and sizing.
  With closes only (e.g. index data), the true range falls back to |close change|.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from config.settings import StockSignalCfg
from core.equity_schemas import EquitySignals
from core.schemas import Bar


@dataclass(frozen=True)
class OHLC:
    open: NDArray[np.float64]
    high: NDArray[np.float64]
    low: NDArray[np.float64]
    close: NDArray[np.float64]

    @classmethod
    def from_bars(cls, bars: Sequence[Bar]) -> "OHLC":
        def arr(f: str) -> NDArray[np.float64]:
            return np.array([getattr(b, f) for b in bars], dtype=np.float64)

        return cls(arr("open"), arr("high"), arr("low"), arr("close"))

    @classmethod
    def from_closes(cls, closes: Sequence[float] | NDArray[np.float64]) -> "OHLC":
        c = np.asarray(closes, dtype=np.float64)
        return cls(c, c, c, c)


def atr(x: OHLC, period: int = 14) -> float:
    """Wilder's average true range of the last ``period`` days."""
    c = x.close
    if c.size < period + 1:
        raise ValueError(f"need {period + 1} bars for ATR({period})")
    prev = c[:-1]
    h, lo = x.high[1:], x.low[1:]
    tr = np.maximum.reduce([h - lo, np.abs(h - prev), np.abs(lo - prev)])
    if not np.any(tr > 0):
        raise ValueError("flat price series: ATR is zero")
    a = float(tr[:period].mean())
    for v in tr[period:]:
        a = (a * (period - 1) + float(v)) / period
    return a


def compute_signals(x: OHLC, cfg: StockSignalCfg) -> EquitySignals:
    c = x.close
    need = max(cfg.slow_ma, cfg.momentum_lookback + 1, cfg.atr_period + 1)
    if c.size < need:
        raise ValueError(f"need {need} daily bars, have {c.size}")
    close = float(c[-1])
    sma_fast = float(c[-cfg.fast_ma:].mean())
    sma_slow = float(c[-cfg.slow_ma:].mean())
    mom = float(c[-1 - cfg.momentum_skip] / c[-1 - cfg.momentum_lookback] - 1.0)
    r1m = float(c[-1] / c[-1 - cfg.momentum_skip] - 1.0)
    a = atr(x, cfg.atr_period)
    rets = np.diff(np.log(c[-21:]))
    vol = float(np.std(rets, ddof=1) * math.sqrt(252)) if rets.size > 2 else math.nan
    hi = float(x.high[-252:].max())
    return EquitySignals(
        close=close, sma_fast=sma_fast, sma_slow=sma_slow, momentum_12_1=mom, return_1m=r1m, atr=a,
        atr_pct=a / close, vol_20d=vol, high_52w=hi, pct_from_high=close / hi - 1.0,
        uptrend=close > sma_slow and sma_fast > sma_slow,
    )


def trend_score(s: EquitySignals) -> float:
    """Trend/momentum factor in [-1, 1]: momentum scaled by volatility, plus trend structure."""
    vol = s.vol_20d if math.isfinite(s.vol_20d) and s.vol_20d > 0 else 0.3
    mom = math.tanh(s.momentum_12_1 / max(vol, 0.05))  # momentum per unit of risk
    structure = (0.5 if s.close > s.sma_slow else -0.5) + (0.5 if s.sma_fast > s.sma_slow else -0.5)
    near_high = 1.0 + 4.0 * max(s.pct_from_high, -0.25)  # 1 at the high, 0 when 25%+ below
    return max(-1.0, min(1.0, 0.5 * mom + 0.3 * structure + 0.2 * (near_high * 2 - 1)))


def volatility_score(s: EquitySignals) -> float:
    """Prefer calmer stocks (low-volatility effect): +1 at ~15% vol, -1 at ~75%+."""
    v = s.vol_20d if math.isfinite(s.vol_20d) else 0.4
    return max(-1.0, min(1.0, 1.0 - 2.0 * (v - 0.15) / 0.60))


def trade_levels(entry: float, atr_value: float, stop_mult: float, target_r: float | None) -> tuple[float, float | None]:
    stop = entry - stop_mult * atr_value
    if stop <= 0:
        raise ValueError("stop would be at or below zero: volatility too high for this stop multiple")
    target = entry + target_r * (entry - stop) if target_r else None
    return round(stop, 2), (round(target, 2) if target else None)


def position_size(equity: float, cash: float, entry: float, stop: float, risk_pct: float,
                  max_position_pct: float, cash_reserve_pct: float, commission: float) -> tuple[int, str]:
    """
    Whole shares such that (a) a stop-out loses at most ``risk_pct`` of equity, (b) the
    position is at most ``max_position_pct`` of equity, and (c) cost plus commission fits
    in cash above the reserve. Cash account: no borrowing. Returns (shares, binding rule).
    """
    risk_per_share = entry - stop
    if risk_per_share <= 0 or entry <= 0:
        return 0, "invalid stop"
    by_risk = math.floor(risk_pct * equity / risk_per_share)
    by_size = math.floor(max_position_pct * equity / entry)
    spendable = cash - cash_reserve_pct * equity - commission
    by_cash = math.floor(max(spendable, 0.0) / entry)
    shares = max(min(by_risk, by_size, by_cash), 0)
    binding = min((by_risk, "1% risk rule"), (by_size, "max position size"), (by_cash, "available cash"))[1]
    return shares, binding


def update_trailing_stop(stop: float, highest_close: float, atr_value: float, mult: float) -> float:
    """The stop only ever moves up."""
    return round(max(stop, highest_close - mult * atr_value), 2)
