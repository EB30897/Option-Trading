"""
Agent 5 - Chief Orchestrator / Consensus.

Turns the three analysis reports into one direction-aligned score per candidate,
resolves conflicts between them, then walks the ranked list through the Risk
Manager (which can veto anything) to produce the day's trade plan.
"""

from __future__ import annotations

import math

from agents.risk import RiskManagerAgent
from core import clock
from config.settings import Settings
from core.schemas import (
    AgentStatus,
    CandidateTrade,
    CommitteeState,
    OrderLeg,
    OrderRequest,
    PlanEntry,
    Position,
    RiskDecision,
    ScoredCandidate,
    TickerState,
    TradePlan,
    Verdict,
)
from quant.options_math import CONTRACT_MULTIPLIER as M


def _clip(x: float) -> float:
    return max(-1.0, min(1.0, x))


class ChiefOrchestratorAgent:
    name = "chief_orchestrator"

    def __init__(self, settings: Settings, risk: RiskManagerAgent) -> None:
        self.settings = settings
        self.risk = risk

    # ---- scoring ---------------------------------------------------------------------

    def score_ticker(self, ts: TickerState) -> list[ScoredCandidate]:
        if ts.quant is None or ts.quant.vol is None:
            return []
        sc = self.settings.scoring
        vol = ts.quant.vol
        fund, sent = ts.fundamental, ts.sentiment
        fund_ok = fund is not None and fund.meta.status != AgentStatus.ERROR
        sent_ok = sent is not None and sent.meta.status != AgentStatus.ERROR

        fund_bias = fund.directional_bias if fund_ok and fund else 0.0
        news_signal = sent.effective_signal if sent_ok and sent and not sent.stale else 0.0

        # Breaking news: a fresh, high-impact headline outranks slow-moving fundamentals.
        breaking = None
        if sent_ok and sent:
            fresh = [h for h in sent.headlines
                     if h.impact >= sc.conflict.breaking_news_impact
                     and h.freshness_weight >= sc.conflict.breaking_news_min_freshness
                     and abs(h.polarity) > 0.3]
            breaking = max(fresh, key=lambda h: h.impact * h.freshness_weight, default=None)

        out: list[ScoredCandidate] = []
        for cand in ts.quant.candidates:
            d = cand.direction.sign
            weights = dict(sc.weights)
            conflicts: list[str] = []
            adjustments: list[str] = []
            eligible, why = True, None

            vol_edge = (vol.forecast_vol - vol.atm_iv) / vol.atm_iv  # >0 => options look cheap
            ivr_tilt = (50.0 - vol.iv_rank) / 50.0  # >0 => IV low vs its own history
            vol_factor = 0.5 * _clip(4.0 * vol_edge) + 0.5 * ivr_tilt
            if cand.is_credit:
                vol_factor = -vol_factor  # short premium wants rich, high-rank IV

            factors = {
                "fundamental": _clip(fund_bias * d),
                "sentiment": _clip(news_signal * d),
                "quant_edge": _clip(2.0 * cand.quant_score - 1.0),
                "volatility": _clip(vol_factor),
            }

            if breaking is not None:
                weights["sentiment"] += weights["fundamental"]
                weights["fundamental"] = 0.0
                adjustments.append(
                    f"breaking {breaking.catalyst.value} news overrides fundamentals: '{breaking.headline}'"
                )
                if breaking.polarity * d < 0:
                    eligible, why = False, "trade direction opposes fresh high-impact news"

            disagree = (
                fund_bias * news_signal < 0
                and min(abs(fund_bias), abs(news_signal)) >= sc.conflict.min_signal
                and abs(fund_bias - news_signal) > sc.conflict.disagreement_threshold
            )
            if disagree:
                conflicts.append(f"fundamentals ({fund_bias:+.2f}) disagree with news ({news_signal:+.2f})")
            if not fund_ok:
                conflicts.append("fundamental agent errored: factor zeroed")
            if not sent_ok:
                conflicts.append("sentiment agent errored: factor zeroed")
            if fund and fund.next_earnings_date and fund.next_earnings_date <= cand.expiration:
                conflicts.append(f"earnings {fund.next_earnings_date} before expiry {cand.expiration}")
            if sent and sent.macro_risk_flag:
                conflicts.append("high-impact macro event inside the next few sessions")
            if ts.filings and ts.filings.red_flags:
                conflicts.append(f"red 8-K items: {'; '.join(ts.filings.red_flags)}")
            elif ts.filings and ts.filings.amber_flags:
                conflicts.append(f"amber 8-K items: {'; '.join(ts.filings.amber_flags)}")

            total_w = sum(weights.values())
            composite = sum(factors[k] * weights[k] for k in factors) / total_w
            if disagree and breaking is None:
                composite -= sc.conflict.disagreement_penalty
                adjustments.append(f"disagreement penalty -{sc.conflict.disagreement_penalty}")
            elif disagree:
                adjustments.append("disagreement resolved in favour of breaking news (no penalty)")
            composite = _clip(composite)

            if eligible and composite < sc.min_composite:
                eligible, why = False, f"composite {composite:+.3f} below threshold {sc.min_composite}"

            out.append(ScoredCandidate(
                candidate=cand, factor_scores={k: round(v, 4) for k, v in factors.items()},
                weights={k: round(v / total_w, 4) for k, v in weights.items()}, composite=round(composite, 4),
                conflicts=conflicts, adjustments=adjustments, eligible=eligible, ineligible_reason=why,
            ))
        return sorted(out, key=lambda s: -s.composite)

    # ---- consensus + risk gating -----------------------------------------------------

    def build_plan(self, state: CommitteeState, trades_today: int = 0) -> TradePlan:
        sc = self.settings.scoring
        trade_budget = max(sc.max_trades_per_day - trades_today, 0)
        rationale: list[str] = []
        all_scored: list[ScoredCandidate] = []
        for ts in state.tickers.values():
            ts.scored = self.score_ticker(ts)
            all_scored.extend(ts.scored)
            if ts.scored:
                best = ts.scored[0]
                rationale.append(
                    f"{ts.ticker}: best {best.candidate.strategy.value} composite {best.composite:+.3f} "
                    f"({', '.join(f'{k} {v:+.2f}' for k, v in best.factor_scores.items())})"
                )
            else:
                rationale.append(f"{ts.ticker}: no candidates passed the quant filters")

        breakers = self.risk.circuit_breakers(state.account, state.vix)
        tripped = [b for b in breakers if not b.passed]
        eligible = sorted((s for s in all_scored if s.eligible), key=lambda s: -s.composite)
        plan = TradePlan(run_id=state.run_id, as_of=clock.now(), mode=self.settings.mode,
                         watchlist=state.watchlist, candidates_considered=len(all_scored),
                         entries=[], vetoed=[], rationale=rationale)
        if tripped:
            plan.no_trade_reason = "circuit breaker: " + ", ".join(f"{b.name}={b.value} (limit {b.limit})"
                                                                     for b in tripped)
            return plan
        if not eligible:
            plan.no_trade_reason = "no candidate cleared the consensus threshold"
            return plan
        if trade_budget == 0:
            plan.no_trade_reason = f"daily trade limit reached ({sc.max_trades_per_day})"
            return plan

        # Walk candidates best-first; each approval updates a shadow account so later
        # decisions see the Greeks and position count of earlier ones.
        shadow = state.account.model_copy(deep=True)
        taken: set[str] = set()
        decisions: list[RiskDecision] = []
        for s in eligible:
            if len(plan.entries) >= trade_budget:
                break
            c = s.candidate
            if c.ticker in taken:
                continue
            ts = state.tickers[c.ticker]
            decision = self.risk.evaluate(c, shadow, state.vix, ts.fundamental, ts.sentiment,
                                          ts.quant.vol if ts.quant else None, vix3m=state.vix3m, filings=ts.filings)
            decisions.append(decision)
            if decision.verdict is Verdict.VETOED:
                plan.vetoed.append(decision)
                continue
            taken.add(c.ticker)
            shadow.positions.append(self._as_position(c, decision))
            shadow.buying_power -= decision.capital_at_risk
            plan.entries.append(PlanEntry(rank=len(plan.entries) + 1, scored=s, risk=decision,
                                          order=self.make_order(c, decision.contracts)))
        state.risk_decisions = decisions
        if not plan.entries:
            plan.no_trade_reason = f"all {len(decisions)} eligible candidates were vetoed by risk"
        return plan

    @staticmethod
    def _as_position(c: CandidateTrade, d: RiskDecision) -> Position:
        return Position(candidate_id=c.id, ticker=c.ticker, strategy=c.strategy, legs=c.legs,
                        contracts=d.contracts, entry_price=c.risk.net_debit / M, greeks_per_unit=c.greeks,
                        max_loss_per_unit=c.risk.max_loss, stop_loss=d.stop_loss, take_profit=d.take_profit)

    @staticmethod
    def make_order(c: CandidateTrade, contracts: int) -> OrderRequest:
        net = c.risk.net_debit / M
        return OrderRequest(
            ticker=c.ticker, strategy=c.strategy, candidate_id=c.id,
            legs=[OrderLeg(occ_symbol=leg.occ_symbol, side=leg.side, quantity=leg.ratio * contracts,
                           position_intent="buy_to_open" if leg.side == "buy" else "sell_to_open")
                  for leg in c.legs],
            limit_price=max(round(abs(net), 2), 0.01), price_effect="debit" if net > 0 else "credit",
        )


def open_position_from_entry(entry: PlanEntry, fill_price: float | None) -> Position:
    c, d = entry.scored.candidate, entry.risk
    price = c.risk.net_debit / M
    if fill_price is not None and math.isfinite(fill_price):
        price = fill_price if price > 0 else -fill_price
    pos = ChiefOrchestratorAgent._as_position(c, d)
    pos.entry_price = price
    return pos
