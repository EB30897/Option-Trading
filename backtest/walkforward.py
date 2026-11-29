"""
Walk-forward backtest of the Options Quant agent, which is where EV and PoP come from.

On every ``step``-th session the clock is frozen at that day's close, the *unchanged*
production Quant agent runs against the point-in-time market, its top candidates per
ticker are recorded, and each one is settled at its expiry close. Fundamental and news
agents are excluded because there is no point-in-time history for them. This tests the
math and the vol forecast, not the full committee's selection.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime, time, timezone

from agents.quant_agent import OptionsQuantAgent
from backtest.calibration import Outcome, settle
from backtest.historical import HistoricalModelMarket, StaticFundamentals
from config.settings import Settings
from core import clock
from core.schemas import AccountState, CommitteeState


async def walk_forward(
    settings: Settings,
    market: HistoricalModelMarket,
    tickers: list[str],
    step_days: int = 5,
    warmup_days: int = 150,
    top_n: int = 3,
    dividend_yield: float = 0.0,
    progress: Callable[[str], None] | None = None,
) -> list[Outcome]:
    quant = OptionsQuantAgent(settings, market, StaticFundamentals(dividend_yield), iv_store=None)
    days = market.trading_days(tickers[0])
    horizon_cut = len(days) - 1
    decision_days = days[warmup_days:horizon_cut:step_days]
    dummy = AccountState(equity=1.0, start_of_day_equity=1.0, cash=1.0, buying_power=1.0)
    outcomes: list[Outcome] = []
    for n, d in enumerate(decision_days):
        at = datetime.combine(d, time(20, 0), tzinfo=timezone.utc)
        with clock.frozen(at):
            state = CommitteeState(watchlist=tickers, account=dummy)
            reports = await asyncio.gather(*(quant.run(state, t) for t in tickers))
        for rep in reports:
            for cand in sorted(rep.candidates, key=lambda c: -c.quant_score)[:top_n]:
                px = market.settlement_price(cand.ticker, cand.expiration)
                if px is not None:
                    outcomes.append(settle(cand, px, as_of=d, source="walkforward"))
        if progress and (n % 10 == 0 or n == len(decision_days) - 1):
            progress(f"{d}: {n + 1}/{len(decision_days)} decision dates, {len(outcomes)} settled outcomes")
    return outcomes
