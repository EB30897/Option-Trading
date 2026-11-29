"""
Settlement of candidates at expiry and calibration of the committee's predictions.

Two questions get answered:

1. **Is the PoP calibrated?** Reliability buckets (predicted PoP vs realised win rate)
   and Brier score. The *Brier skill* vs the market-implied PoP shows whether the
   forecast adds anything over just trusting the option prices.
2. **Is the EV calibrated?** Mean predicted vs mean realised P&L per trade, with a
   95% CI from a *cluster bootstrap by decision date*. Candidates chosen on the same
   day share one market path, so naive standard errors would be far too optimistic.

Everything is hold-to-expiry, which is exactly what EV and PoP predict. Managed exits
(stops/targets) change realised P&L and are a separate question.
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import date

import numpy as np
from pydantic import BaseModel, ConfigDict

from core.schemas import CandidateTrade
from quant.options_math import CONTRACT_MULTIPLIER as M
from quant.options_math import Leg, payoff_at_expiry


class Outcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    ticker: str
    strategy: str
    direction: str
    as_of: date
    expiration: date
    settle_price: float
    predicted_pop: float
    market_pop: float
    predicted_ev: float  # USD per unit
    max_loss: float  # USD per unit, positive
    net_debit: float  # USD per unit (>0 paid)
    realized_pnl: float  # USD per unit, hold to expiry
    quant_score: float
    forecast_vol: float | None = None
    pop_model: str = "flat"
    source: str = "walkforward"

    @property
    def win(self) -> bool:
        return self.realized_pnl > 0


def settle(c: CandidateTrade, settle_price: float, as_of: date, source: str = "walkforward") -> Outcome:
    """Hold-to-expiry P&L per strategy unit, at the modelled entry price."""
    legs = [Leg(leg.kind.value, leg.strike, leg.ratio if leg.side == "buy" else -leg.ratio, leg.fill_price)
            for leg in c.legs]
    payoff = float(payoff_at_expiry(legs, [settle_price])[0]) * M
    return Outcome(
        candidate_id=c.id, ticker=c.ticker, strategy=c.strategy.value, direction=c.direction.value, as_of=as_of,
        expiration=c.expiration, settle_price=settle_price, predicted_pop=c.risk.pop_forecast,
        market_pop=c.risk.pop_risk_neutral, predicted_ev=c.risk.expected_value, max_loss=c.risk.max_loss,
        net_debit=c.risk.net_debit, realized_pnl=round(payoff - c.risk.net_debit, 4), quant_score=c.quant_score,
        forecast_vol=c.risk.forecast_vol, pop_model=c.risk.pop_model, source=source,
    )


class ReliabilityBucket(BaseModel):
    lo: float
    hi: float
    n: int
    mean_predicted: float
    realized_rate: float


class StrategyStats(BaseModel):
    n: int
    mean_predicted_ev: float
    mean_realized_pnl: float
    mean_predicted_pop: float
    win_rate: float


class CalibrationReport(BaseModel):
    n: int
    n_decision_dates: int
    brier_forecast: float
    brier_market: float
    brier_skill_vs_market: float  # >0 => forecast PoP beats market-implied PoP
    reliability: list[ReliabilityBucket]
    mean_predicted_ev: float
    mean_realized_pnl: float
    mean_ev_error: float  # realized - predicted
    ev_error_ci95: tuple[float, float]
    mean_realized_return_on_risk: float
    ev_slope: float | None  # OLS realized ~ a + b*predicted; ideal b == 1
    ev_intercept: float | None
    by_strategy: dict[str, StrategyStats]
    verdicts: list[str]


def _cluster_bootstrap_mean(values: np.ndarray, clusters: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    groups = defaultdict(list)
    for v, c in zip(values, clusters):
        groups[c].append(v)
    sums = np.array([sum(g) for g in groups.values()])
    counts = np.array([len(g) for g in groups.values()])
    rng = np.random.default_rng(seed)
    k = len(sums)
    idx = rng.integers(0, k, size=(n_boot, k))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def calibration_report(outcomes: list[Outcome], n_buckets: int = 10, n_boot: int = 2000, seed: int = 0) -> CalibrationReport:
    if not outcomes:
        raise ValueError("no outcomes to evaluate")
    pred = np.array([o.predicted_pop for o in outcomes])
    mkt = np.array([o.market_pop for o in outcomes])
    won = np.array([1.0 if o.win else 0.0 for o in outcomes])
    ev = np.array([o.predicted_ev for o in outcomes])
    pnl = np.array([o.realized_pnl for o in outcomes])
    risk = np.array([o.max_loss for o in outcomes])
    clusters = np.array([o.as_of.isoformat() for o in outcomes])

    brier_f = float(np.mean((pred - won) ** 2))
    brier_m = float(np.mean((mkt - won) ** 2))
    skill = 1.0 - brier_f / brier_m if brier_m > 0 else 0.0

    edges = np.linspace(0, 1, n_buckets + 1)
    buckets = []
    for lo, hi in zip(edges, edges[1:]):
        mask = (pred >= lo) & ((pred < hi) if hi < 1 else (pred <= hi))
        if mask.any():
            buckets.append(ReliabilityBucket(lo=round(float(lo), 2), hi=round(float(hi), 2), n=int(mask.sum()),
                                             mean_predicted=round(float(pred[mask].mean()), 4),
                                             realized_rate=round(float(won[mask].mean()), 4)))

    err = pnl - ev
    ci = _cluster_bootstrap_mean(err, clusters, n_boot, seed)
    slope = intercept = None
    if len(outcomes) >= 10 and np.std(ev) > 1e-9:
        b, a = np.polyfit(ev, pnl, 1)
        slope, intercept = float(b), float(a)

    by: dict[str, list[Outcome]] = defaultdict(list)
    for o in outcomes:
        by[o.strategy].append(o)
    by_strategy = {
        k: StrategyStats(n=len(v), mean_predicted_ev=round(float(np.mean([o.predicted_ev for o in v])), 2),
                         mean_realized_pnl=round(float(np.mean([o.realized_pnl for o in v])), 2),
                         mean_predicted_pop=round(float(np.mean([o.predicted_pop for o in v])), 4),
                         win_rate=round(float(np.mean([o.win for o in v])), 4))
        for k, v in sorted(by.items())
    }

    n_dates = len(set(clusters))
    verdicts: list[str] = []
    if len(outcomes) < 100 or n_dates < 20:
        verdicts.append(f"only {len(outcomes)} outcomes over {n_dates} decision dates: treat every "
                        "conclusion below as preliminary")
    if ci[0] > 0:
        verdicts.append(f"EV is UNDER-predicted: realised beats predicted by ${err.mean():+.2f}/unit "
                        f"(95% CI {ci[0]:+.2f} to {ci[1]:+.2f})")
    elif ci[1] < 0:
        verdicts.append(f"EV is OVER-predicted: realised trails predicted by ${err.mean():+.2f}/unit "
                        f"(95% CI {ci[0]:+.2f} to {ci[1]:+.2f}). Do not trust the edge as stated")
    else:
        verdicts.append(f"EV error ${err.mean():+.2f}/unit is not statistically distinguishable from 0 "
                        f"(95% CI {ci[0]:+.2f} to {ci[1]:+.2f})")
    if skill > 0.01:
        verdicts.append(f"forecast PoP beats market-implied PoP (Brier skill {skill:+.1%})")
    elif skill < -0.01:
        verdicts.append(f"forecast PoP is WORSE than market-implied PoP (Brier skill {skill:+.1%})")
    else:
        verdicts.append(f"forecast PoP is no better than market-implied PoP (Brier skill {skill:+.1%})")
    worst = max(buckets, key=lambda b: abs(b.mean_predicted - b.realized_rate) if b.n >= 20 else 0.0, default=None)
    if worst is not None and worst.n >= 20 and abs(worst.mean_predicted - worst.realized_rate) > 0.1:
        verdicts.append(f"PoP miscalibrated in [{worst.lo:.1f},{worst.hi:.1f}): predicted "
                        f"{worst.mean_predicted:.0%}, realised {worst.realized_rate:.0%} (n={worst.n})")

    return CalibrationReport(
        n=len(outcomes), n_decision_dates=n_dates, brier_forecast=round(brier_f, 5), brier_market=round(brier_m, 5),
        brier_skill_vs_market=round(skill, 5), reliability=buckets, mean_predicted_ev=round(float(ev.mean()), 2),
        mean_realized_pnl=round(float(pnl.mean()), 2), mean_ev_error=round(float(err.mean()), 2),
        ev_error_ci95=(round(ci[0], 2), round(ci[1], 2)),
        mean_realized_return_on_risk=round(float(np.mean(pnl / np.where(risk > 0, risk, math.inf))), 5),
        ev_slope=None if slope is None else round(slope, 4),
        ev_intercept=None if intercept is None else round(intercept, 2),
        by_strategy=by_strategy, verdicts=verdicts,
    )


def format_report(rep: CalibrationReport) -> str:
    lines = [
        "=" * 88,
        f" EV / PoP CALIBRATION   {rep.n} outcomes over {rep.n_decision_dates} decision dates (hold to expiry)",
        "=" * 88,
        f" Brier: forecast {rep.brier_forecast:.4f}  market-implied {rep.brier_market:.4f}  "
        f"skill {rep.brier_skill_vs_market:+.2%}",
        f" EV/unit: predicted ${rep.mean_predicted_ev:+.2f}  realised ${rep.mean_realized_pnl:+.2f}  "
        f"error ${rep.mean_ev_error:+.2f} (95% CI {rep.ev_error_ci95[0]:+.2f}..{rep.ev_error_ci95[1]:+.2f})",
        f" realised return on risk {rep.mean_realized_return_on_risk:+.2%}"
        + (f"   EV slope {rep.ev_slope:.2f} (ideal 1.00)" if rep.ev_slope is not None else ""),
        "-" * 88,
        " PoP reliability       n   predicted   realised",
    ]
    for b in rep.reliability:
        lines.append(f"   [{b.lo:.1f}, {b.hi:.1f})   {b.n:>6}   {b.mean_predicted:>9.1%}   {b.realized_rate:>8.1%}")
    lines += ["-" * 88, f" {'strategy':<26}{'n':>6}{'pred EV':>10}{'real P&L':>10}{'pred PoP':>10}{'win%':>8}"]
    for k, s in rep.by_strategy.items():
        lines.append(f" {k:<26}{s.n:>6}{s.mean_predicted_ev:>10.2f}{s.mean_realized_pnl:>10.2f}"
                     f"{s.mean_predicted_pop:>10.1%}{s.win_rate:>8.1%}")
    lines += ["-" * 88] + [f" * {v}" for v in rep.verdicts] + ["=" * 88]
    return "\n".join(lines)
