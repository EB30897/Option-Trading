"""Stock strategy agent: trend + momentum + volatility from daily bars, with ATR-based levels."""

from __future__ import annotations

import asyncio

from agents.base import BaseAgent
from config.settings import Settings
from core.equity_schemas import EquityCandidate, EquityReport
from core.schemas import AgentMeta, AgentStatus, CommitteeState
from data_feeds.base import MarketDataProvider
from quant.equity_signals import OHLC, compute_signals, trade_levels, trend_score


class EquityStrategyAgent(BaseAgent[EquityReport]):
    name = "equity_strategy"

    def __init__(self, settings: Settings, market: MarketDataProvider) -> None:
        super().__init__(settings)
        self.market = market

    async def _run(self, state: CommitteeState, ticker: str, meta: AgentMeta) -> EquityReport:
        cfg = self.settings.stocks
        bars, quote = await asyncio.gather(self.market.get_daily_bars(ticker, 300), self.market.get_quote(ticker))
        sig = compute_signals(OHLC.from_bars(bars), cfg.signals)
        entry = quote.ask or quote.last
        t = trend_score(sig)
        meta.reasoning.append(
            f"close {sig.close:.2f}, 50d {sig.sma_fast:.2f}, 200d {sig.sma_slow:.2f}, 12-1 momentum "
            f"{sig.momentum_12_1:+.1%}, ATR {sig.atr:.2f} ({sig.atr_pct:.1%}), 20d vol {sig.vol_20d:.0%}, "
            f"{sig.pct_from_high:+.1%} from 52w high -> trend score {t:+.2f}")
        if cfg.require_uptrend and not sig.uptrend:
            return EquityReport(meta=meta, ticker=ticker, candidate=None,
                                reason="not in an uptrend (needs close > 200-day and 50-day > 200-day)")
        if sig.momentum_12_1 <= cfg.min_momentum:
            return EquityReport(meta=meta, ticker=ticker, candidate=None,
                                reason=f"12-1 month momentum {sig.momentum_12_1:+.1%} is not above {cfg.min_momentum:+.1%}")
        try:
            stop, target = trade_levels(entry, sig.atr, cfg.risk.stop_atr_multiple, cfg.risk.take_profit_r)
        except ValueError as exc:
            meta.status = AgentStatus.DEGRADED
            return EquityReport(meta=meta, ticker=ticker, candidate=None, reason=str(exc))
        risk = entry - stop
        just = [
            f"buy {ticker} near {entry:.2f}; stop {stop:.2f} ({cfg.risk.stop_atr_multiple:g} x ATR, "
            f"{risk / entry:.1%} below entry)" + (f"; target {target:.2f} ({cfg.risk.take_profit_r:g}R)" if target else ""),
            f"uptrend: close {sig.close:.2f} > 200-day {sig.sma_slow:.2f}, 50-day {sig.sma_fast:.2f} > 200-day",
            f"12-1 month momentum {sig.momentum_12_1:+.1%}; last month {sig.return_1m:+.1%}; "
            f"{sig.pct_from_high:+.1%} from 52-week high",
            f"daily range (ATR) {sig.atr:.2f} = {sig.atr_pct:.1%}; 20-day volatility {sig.vol_20d:.0%}",
        ]
        cand = EquityCandidate(ticker=ticker, entry=round(entry, 2), stop=stop, target=target,
                               risk_per_share=round(risk, 4), signals=sig, trend_score=round(t, 4), justification=just)
        return EquityReport(meta=meta, ticker=ticker, candidate=cand)

    def fallback(self, ticker: str, meta: AgentMeta) -> EquityReport:
        return EquityReport(meta=meta, ticker=ticker, candidate=None, reason=meta.error or "agent failed")
