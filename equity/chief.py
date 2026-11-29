"""Stock-mode consensus: weighted factor score, conflict notes, then risk-gated plan."""

from __future__ import annotations

from datetime import date

from config.settings import Settings
from core import clock
from core.equity_schemas import EquityOrder, EquityPlan, EquityPlanEntry, EquityState, EquityTickerState, ScoredEquity
from core.schemas import AgentStatus
from equity.risk import EquityRiskManager
from quant.equity_signals import volatility_score


def _clip(x: float) -> float:
    return max(-1.0, min(1.0, x))


class EquityChief:
    name = "equity_chief"

    def __init__(self, settings: Settings, risk: EquityRiskManager) -> None:
        self.settings = settings
        self.risk = risk

    def score(self, ts: EquityTickerState) -> ScoredEquity | None:
        if ts.equity is None or ts.equity.candidate is None:
            return None
        c = ts.equity.candidate
        cfg = self.settings.stocks
        f, s = ts.fundamental, ts.sentiment
        fund = f.directional_bias if f and f.meta.status != AgentStatus.ERROR else 0.0
        news = s.effective_signal if s and s.meta.status != AgentStatus.ERROR and not s.stale else 0.0
        factors = {"fundamental": _clip(fund), "sentiment": _clip(news), "trend": _clip(c.trend_score),
                   "volatility": _clip(volatility_score(c.signals))}
        w = cfg.weights
        total = sum(w.values()) or 1.0
        composite = _clip(sum(factors[k] * w.get(k, 0.0) for k in factors) / total)
        conflicts = []
        if news < -0.3:
            conflicts.append(f"negative news ({news:+.2f}) against an uptrend")
        if fund < -0.3:
            conflicts.append(f"weak fundamentals ({fund:+.2f})")
        if ts.filings and (ts.filings.red_flags or ts.filings.amber_flags):
            conflicts.append("8-K items: " + "; ".join(ts.filings.red_flags + ts.filings.amber_flags))
        eligible, why = True, None
        if composite < cfg.min_composite:
            eligible, why = False, f"composite {composite:+.3f} below {cfg.min_composite}"
        return ScoredEquity(candidate=c, factor_scores={k: round(v, 4) for k, v in factors.items()},
                            weights={k: round(v / total, 4) for k, v in w.items()}, composite=round(composite, 4),
                            conflicts=conflicts, eligible=eligible, ineligible_reason=why)

    def build_plan(self, state: EquityState) -> EquityPlan:
        cfg = self.settings.stocks
        today: date = state.as_of_date or clock.today()
        rationale, scored = [], []
        for ts in state.tickers.values():
            ts.scored = self.score(ts)
            if ts.scored:
                scored.append(ts.scored)
                rationale.append(f"{ts.ticker}: composite {ts.scored.composite:+.3f} ("
                                 + ", ".join(f"{k} {v:+.2f}" for k, v in ts.scored.factor_scores.items()) + ")")
            else:
                reason = ts.equity.reason if ts.equity else "no data"
                rationale.append(f"{ts.ticker}: no buy setup ({reason})")
        plan = EquityPlan(run_id=state.run_id, as_of=clock.now(), mode=self.settings.mode, watchlist=state.watchlist,
                          candidates_considered=len(scored), entries=[], vetoed=[], rationale=rationale)
        tripped = [b for b in self.risk.circuit_breakers(state.account, state.vix) if not b.passed]
        if tripped:
            plan.no_trade_reason = "circuit breaker: " + ", ".join(f"{b.name}={b.value} (limit {b.limit})" for b in tripped)
            return plan
        eligible = sorted((s for s in scored if s.eligible), key=lambda s: -s.composite)
        budget = max(cfg.risk.max_trades_per_day - state.trades_today, 0)
        if not eligible:
            plan.no_trade_reason = "no stock cleared the buy criteria today"
            return plan
        if budget == 0:
            plan.no_trade_reason = f"daily trade limit reached ({cfg.risk.max_trades_per_day})"
            return plan
        shadow = state.account.model_copy(deep=True)
        from core.equity_schemas import StockPosition

        for s in eligible:
            if len(plan.entries) >= budget:
                break
            ts = state.tickers[s.candidate.ticker]
            d = self.risk.evaluate(s.candidate, shadow, state.vix, ts.fundamental, ts.filings, today)
            if d.verdict == "VETOED":
                plan.vetoed.append(d)
                continue
            c = s.candidate
            limit = round(c.entry * (1 + cfg.risk.limit_buffer_pct), 2)
            order = EquityOrder(ticker=c.ticker, side="buy", shares=d.shares, limit_price=limit, candidate_id=c.id,
                                reason="entry")
            plan.entries.append(EquityPlanEntry(rank=len(plan.entries) + 1, scored=s, risk=d, order=order))
            shadow.cash -= d.position_value + cfg.risk.commission_per_order
            shadow.positions.append(StockPosition(ticker=c.ticker, shares=d.shares, entry_price=c.entry, stop=c.stop,
                                                  target=c.target, highest_close=c.entry, atr_at_entry=c.signals.atr))
        if not plan.entries:
            plan.no_trade_reason = f"all {len(plan.vetoed)} buy candidates were vetoed by risk"
        return plan
