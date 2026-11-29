"""
Replay the audit trail: settle every past candidate whose expiry has passed, using the
real (or configured) market data provider's closing price on expiry day, and score
the committee's predictions with :func:`calibration_report`.

The live loop re-scores the same structure many times a day, so candidates are
de-duplicated on (ticker, strategy, legs, decision date), keeping the first.
"""

from __future__ import annotations

from datetime import date

from backtest.calibration import Outcome, settle
from core import clock
from core.schemas import ScoredCandidate
from data_feeds.base import MarketDataProvider
from storage.audit import AuditStore


async def replay_audit(audit: AuditStore, market: MarketDataProvider, scope: str = "approved") -> list[Outcome]:
    today = clock.today()
    rows = await audit.scored_for_replay(scope, before=today)
    seen: set[tuple[object, ...]] = set()
    pending: list[tuple[ScoredCandidate, date]] = []
    for sc, as_of in rows:
        c = sc.candidate
        key = (c.ticker, c.strategy.value, tuple(leg.occ_symbol for leg in c.legs), as_of)
        if key not in seen:
            seen.add(key)
            pending.append((sc, as_of))

    closes: dict[str, dict[date, float]] = {}
    for ticker in {sc.candidate.ticker for sc, _ in pending}:
        earliest = min(sc.candidate.expiration for sc, _ in pending if sc.candidate.ticker == ticker)
        bars = await market.get_daily_bars(ticker, (today - earliest).days + 10)
        closes[ticker] = {b.day: b.close for b in bars}

    outcomes = []
    for sc, as_of in pending:
        c = sc.candidate
        series = closes.get(c.ticker, {})
        eligible = [d for d in series if d <= c.expiration]
        if not eligible or max(series, default=date.min) < c.expiration:
            continue
        outcomes.append(settle(c, series[max(eligible)], as_of=as_of, source=f"replay:{scope}"))
    await audit.record_outcomes(outcomes)
    return outcomes
