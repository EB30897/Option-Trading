"""Risk manager for long-only shares in a cash account. Veto power; fail-closed on missing data."""

from __future__ import annotations

from datetime import date

from config.settings import Settings
from core.equity_schemas import EquityCandidate, EquityRiskDecision, StockAccount
from core.schemas import AgentMeta, AgentStatus, FilingsReport, FundamentalReport, RiskCheck
from quant.equity_signals import position_size


class EquityRiskManager:
    name = "equity_risk"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def circuit_breakers(self, account: StockAccount, vix: float | None) -> list[RiskCheck]:
        r = self.settings.stocks.risk
        checks = [RiskCheck(name="daily_drawdown", passed=account.daily_drawdown_pct < self.settings.risk.max_daily_drawdown_pct,
                            value=round(account.daily_drawdown_pct, 5), limit=self.settings.risk.max_daily_drawdown_pct)]
        if r.vix_halt_level is not None:
            checks.append(RiskCheck(name="vix_level", passed=vix is not None and vix < r.vix_halt_level, value=vix,
                                    limit=r.vix_halt_level, detail="VIX unavailable => fail closed" if vix is None else ""))
        return checks

    def evaluate(self, cand: EquityCandidate, account: StockAccount, vix: float | None,
                 fundamental: FundamentalReport | None, filings: FilingsReport | None, today: date) -> EquityRiskDecision:
        r = self.settings.stocks.risk
        meta = AgentMeta(agent=self.name, ticker=cand.ticker)
        checks = self.circuit_breakers(account, vix)
        open_pos = [p for p in account.positions if p.status == "open"]
        checks.append(RiskCheck(name="max_positions", passed=len(open_pos) < r.max_positions, value=len(open_pos),
                                limit=r.max_positions))
        held = any(p.ticker == cand.ticker for p in open_pos)
        checks.append(RiskCheck(name="already_held", passed=not held, value=held, limit=False,
                                detail="one position per stock"))

        unknown = fundamental is None or fundamental.meta.status == AgentStatus.ERROR
        earn = None if unknown or fundamental is None else fundamental.next_earnings_date
        days = (earn - today).days if earn else None
        ok = (not unknown) and (days is None or days < 0 or days > r.avoid_earnings_days)
        checks.append(RiskCheck(name="earnings_soon", passed=ok, value="unknown" if unknown else (str(earn) if earn else "none"),
                                limit=f"> {r.avoid_earnings_days} days away",
                                detail="earnings gaps can jump straight through a stop"))

        fcfg = self.settings.filings
        if fcfg.enabled:
            if filings is None or filings.meta.status == AgentStatus.ERROR:
                checks.append(RiskCheck(name="filings_red_flags", passed=not fcfg.fail_closed, value="unavailable"))
            else:
                checks.append(RiskCheck(name="filings_red_flags", passed=not filings.red_flags,
                                        value="; ".join(filings.red_flags) or "none", limit="no red 8-K items"))

        risk_pct = r.risk_per_trade_pct
        if fcfg.enabled and filings is not None and filings.amber_flags:
            risk_pct *= fcfg.amber_size_haircut
            meta.reasoning.append(f"amber 8-K items: risk cut to {risk_pct:.2%}")
        shares, binding = position_size(account.equity, account.cash, cand.entry, cand.stop, risk_pct,
                                        r.max_position_pct, r.cash_reserve_pct, r.commission_per_order)
        value = shares * cand.entry
        at_risk = shares * (cand.entry - cand.stop)
        checks.append(RiskCheck(name="position_size", passed=shares >= 1, value=shares, limit=">= 1 share",
                                detail=f"binding limit: {binding}"))
        checks.append(RiskCheck(name="cash_only", passed=value + r.commission_per_order <= account.cash, value=round(value, 2),
                                limit=round(account.cash, 2), detail="cash account: never borrow"))
        meta.reasoning.append(f"{shares} shares x {cand.entry:.2f} = ${value:,.0f}; ${at_risk:,.0f} at risk to the stop "
                              f"({at_risk / account.equity:.2%} of equity); limited by {binding}")
        failed = [c.name for c in checks if not c.passed]
        approved = not failed
        return EquityRiskDecision(
            meta=meta, candidate_id=cand.id, ticker=cand.ticker, verdict="APPROVED" if approved else "VETOED",
            veto_reasons=failed, shares=shares if approved else 0, position_value=round(value, 2) if approved else 0.0,
            capital_at_risk=round(at_risk, 2) if approved else 0.0,
            risk_pct_of_equity=round(at_risk / account.equity, 6) if account.equity > 0 else 0.0, checks=checks)
