"""Agent 1 - Fundamental Analyst: company health, valuation bias, earnings-window flag."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from agents.base import BaseAgent, lerp_score
from config.settings import Settings
from core.schemas import (
    AgentMeta,
    AgentStatus,
    CommitteeState,
    FairValueBias,
    Fundamentals,
    FundamentalReport,
)
from data_feeds.base import FundamentalsProvider


class FundamentalAnalystAgent(BaseAgent[FundamentalReport]):
    name = "fundamental_analyst"

    def __init__(self, settings: Settings, provider: FundamentalsProvider) -> None:
        super().__init__(settings)
        self.provider = provider

    async def _run(self, state: CommitteeState, ticker: str, meta: AgentMeta) -> FundamentalReport:
        f = await self.provider.get_fundamentals(ticker)
        return self.evaluate(f, meta)

    def evaluate(self, f: Fundamentals, meta: AgentMeta) -> FundamentalReport:
        cfg = self.settings.fundamental
        raw = {
            "eps_growth": lerp_score(f.eps_growth_yoy, cfg.eps_growth_anchors),
            "revenue_growth": lerp_score(f.revenue_growth_yoy, cfg.revenue_growth_anchors),
            "fcf_yield": lerp_score(f.fcf_yield, cfg.fcf_yield_anchors),
            "leverage": lerp_score(f.debt_to_equity, cfg.debt_to_equity_anchors),
            "valuation": lerp_score(f.forward_pe or f.pe_ttm, cfg.forward_pe_anchors),
        }
        missing = [k for k, v in raw.items() if v is None]
        if missing:
            meta.status = AgentStatus.DEGRADED
            meta.reasoning.append(f"missing inputs {missing}: scored neutral (50)")
        sub_scores = {k: (50.0 if v is None else round(v, 2)) for k, v in raw.items()}
        weights = cfg.sub_score_weights
        health = sum(sub_scores[k] * weights.get(k, 0.0) for k in sub_scores) / max(
            sum(weights.get(k, 0.0) for k in sub_scores), 1e-9
        )

        # Valuation bias: growth-adjusted P/E (PEG) where growth is positive; otherwise
        # fall back to absolute forward P/E levels.
        pe = f.forward_pe or f.pe_ttm
        bias = FairValueBias.FAIR
        if pe is not None and pe > 0:
            growth_pct = (f.eps_growth_yoy or 0.0) * 100
            if growth_pct > 1:
                peg = pe / growth_pct
                meta.reasoning.append(f"PEG={peg:.2f} (P/E {pe:.1f} / EPS growth {growth_pct:.1f}%)")
                if peg < cfg.peg_undervalued_below:
                    bias = FairValueBias.UNDERVALUED
                elif peg > cfg.peg_overvalued_above:
                    bias = FairValueBias.OVERVALUED
            else:
                meta.reasoning.append(f"non-positive EPS growth; judged on P/E {pe:.1f} alone")
                bias = FairValueBias.OVERVALUED if pe > 30 else FairValueBias.FAIR
        elif pe is not None and pe <= 0:
            bias = FairValueBias.OVERVALUED
            meta.reasoning.append("negative earnings")

        # Earnings-in-window uses the widest DTE the quant agent may select; the
        # risk agent re-checks against each candidate's exact expiry.
        window = self.settings.quant.dte_max
        today = datetime.now(timezone.utc).date()
        in_window = bool(
            f.next_earnings_date and today <= f.next_earnings_date <= today + timedelta(days=window)
        )

        tilt = {FairValueBias.UNDERVALUED: 0.3, FairValueBias.FAIR: 0.0, FairValueBias.OVERVALUED: -0.3}[bias]
        directional = max(-1.0, min(1.0, (health - 50.0) / 50.0 * 0.7 + tilt))

        meta.reasoning.append(
            "sub-scores " + ", ".join(f"{k}={v:.0f}" for k, v in sub_scores.items())
            + f" -> health {health:.1f}; bias {bias.value}; directional {directional:+.2f}"
        )
        if in_window:
            meta.reasoning.append(f"earnings on {f.next_earnings_date} fall inside the {window}-day window")

        return FundamentalReport(
            meta=meta,
            ticker=f.ticker,
            health_score=round(health, 2),
            fair_value_bias=bias,
            sub_scores=sub_scores,
            earnings_in_window=in_window,
            next_earnings_date=f.next_earnings_date,
            window_days=window,
            directional_bias=round(directional, 4),
            dividend_yield=f.dividend_yield,
        )

    def fallback(self, ticker: str, meta: AgentMeta) -> FundamentalReport:
        return FundamentalReport(
            meta=meta, ticker=ticker, health_score=50.0, fair_value_bias=FairValueBias.FAIR,
            sub_scores={}, earnings_in_window=True,  # unknown earnings => assume the worst
            next_earnings_date=None, window_days=self.settings.quant.dte_max, directional_bias=0.0,
        )
