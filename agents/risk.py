"""Agent 4 - Risk & Portfolio Manager. Hard veto power; sizes every approved trade."""

from __future__ import annotations

import math
import time

from config.settings import Settings
from core.schemas import (
    AccountState,
    AgentMeta,
    AgentStatus,
    CandidateTrade,
    ExitRule,
    FilingsReport,
    FundamentalReport,
    PortfolioGreeks,
    RiskCheck,
    RiskDecision,
    SentimentReport,
    Verdict,
    VolatilityMetrics,
)
from quant.options_math import CONTRACT_MULTIPLIER as M
from quant.options_math import kelly_fraction

_NAKED_LONGS = {"long_call", "long_put"}


def portfolio_greeks(account: AccountState) -> PortfolioGreeks:
    pg = PortfolioGreeks()
    for p in account.open_positions():
        g = p.greeks_per_unit
        pg = PortfolioGreeks(
            delta_dollars=pg.delta_dollars + g.delta_dollars * p.contracts,
            gamma=pg.gamma + g.gamma * p.contracts,
            theta_usd_per_day=pg.theta_usd_per_day + g.theta_usd_per_day * p.contracts,
            vega_usd_per_vol_pt=pg.vega_usd_per_vol_pt + g.vega_usd_per_vol_pt * p.contracts,
        )
    return pg


class RiskManagerAgent:
    """
    Deterministic gatekeeper. Unlike the analysis agents this one is *fail-closed*:
    any missing input that a rule depends on results in a veto, never a pass.
    """

    name = "risk_manager"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def circuit_breakers(self, account: AccountState, vix: float | None) -> list[RiskCheck]:
        cfg = self.settings.risk
        return [
            RiskCheck(name="daily_drawdown", passed=account.daily_drawdown_pct < cfg.max_daily_drawdown_pct,
                      value=round(account.daily_drawdown_pct, 5), limit=cfg.max_daily_drawdown_pct,
                      detail="halt new entries once intraday drawdown breaches the limit"),
            RiskCheck(name="vix_level", passed=vix is not None and vix < cfg.vix_halt_level,
                      value=vix, limit=cfg.vix_halt_level,
                      detail="VIX unavailable => fail closed" if vix is None else ""),
        ]

    def evaluate(
        self,
        cand: CandidateTrade,
        account: AccountState,
        vix: float | None,
        fundamental: FundamentalReport | None,
        sentiment: SentimentReport | None,
        vol: VolatilityMetrics | None,
        vix3m: float | None = None,
        filings: FilingsReport | None = None,
    ) -> RiskDecision:
        t0 = time.perf_counter()
        cfg = self.settings.risk
        meta = AgentMeta(agent=self.name, ticker=cand.ticker)
        checks = self.circuit_breakers(account, vix)
        equity = account.equity
        open_pos = account.open_positions()

        checks.append(RiskCheck(name="max_open_positions", passed=len(open_pos) < cfg.max_open_positions,
                                value=len(open_pos), limit=cfg.max_open_positions))
        same = sum(1 for p in open_pos if p.ticker == cand.ticker)
        checks.append(RiskCheck(name="max_positions_per_ticker", passed=same < cfg.max_positions_per_ticker,
                                value=same, limit=cfg.max_positions_per_ticker))

        # Earnings before expiry: binary gap risk the vol model does not price.
        earnings = fundamental.next_earnings_date if fundamental else None
        unknown = fundamental is None or fundamental.meta.status == AgentStatus.ERROR
        through_earnings = unknown or (earnings is not None and earnings <= cand.expiration)
        if cfg.earnings_policy == "avoid":
            ok = not through_earnings
        elif cfg.earnings_policy == "spreads_only":
            ok = not through_earnings or cand.strategy.value not in _NAKED_LONGS
        else:
            ok = True
        checks.append(RiskCheck(
            name="earnings_policy", passed=ok, value=str(earnings) if earnings else ("unknown" if unknown else "none"),
            limit=cfg.earnings_policy, detail=f"expiry {cand.expiration}",
        ))

        # Vol regime (research/FINDINGS.md section 3): no new short premium in backwardation.
        rg = cfg.regime
        if rg.block_short_premium_in_backwardation and cand.is_credit:
            if vix is not None and vix3m:
                ratio = vix / vix3m
                checks.append(RiskCheck(name="vol_regime", passed=ratio <= rg.backwardation_threshold,
                                        value=round(ratio, 4), limit=rg.backwardation_threshold,
                                        detail="VIX/VIX3M > threshold = backwardation: no new short premium"))
            else:
                checks.append(RiskCheck(name="vol_regime", passed=True, value="n/a", limit=rg.backwardation_threshold,
                                        detail="VIX3M unavailable: regime check skipped"))

        # Material 8-K events (Filings agent). Red items veto; amber items cut size below.
        fcfg = self.settings.filings
        if fcfg.enabled:
            if filings is None or filings.meta.status == AgentStatus.ERROR:
                checks.append(RiskCheck(name="filings_red_flags", passed=not fcfg.fail_closed, value="unavailable",
                                        detail="EDGAR check failed" + ("; fail-closed" if fcfg.fail_closed else "")))
            else:
                checks.append(RiskCheck(name="filings_red_flags", passed=not filings.red_flags,
                                        value="; ".join(filings.red_flags) or "none", limit="no red 8-K items",
                                        detail=f"last {filings.lookback_days} days"))

        max_loss_unit = cand.risk.max_loss
        checks.append(RiskCheck(name="defined_risk", passed=math.isfinite(max_loss_unit) and max_loss_unit > 0,
                                value=max_loss_unit))

        # ---- Sizing ------------------------------------------------------------------
        p_win = cand.risk.pop_forecast
        k_full = kelly_fraction(p_win, cand.risk.expected_win, cand.risk.expected_loss)
        if cfg.sizing == "kelly":
            k_applied = min(k_full * cfg.kelly_fraction, cfg.max_risk_per_trade_pct)
        else:
            k_applied = cfg.max_risk_per_trade_pct
        if sentiment is not None and sentiment.macro_risk_flag:
            k_applied *= cfg.macro_event_size_haircut
            meta.reasoning.append(f"macro event imminent: size x{cfg.macro_event_size_haircut}")
        if filings is not None and filings.amber_flags and fcfg.enabled:
            k_applied *= fcfg.amber_size_haircut
            meta.reasoning.append(f"amber 8-K items {filings.amber_flags}: size x{fcfg.amber_size_haircut}")
        budget = k_applied * equity
        contracts = int(budget // max_loss_unit) if max_loss_unit > 0 else 0
        contracts = min(contracts, cfg.max_contracts_per_trade)
        meta.reasoning.append(
            f"Kelly full {k_full:.4f} (p={p_win:.3f}, win ${cand.risk.expected_win:.0f}, "
            f"loss ${cand.risk.expected_loss:.0f}) -> applied {k_applied:.4f} of equity = ${budget:,.0f} "
            f"/ ${max_loss_unit:,.0f} per unit -> {contracts} contracts"
        )

        # ---- Portfolio Greek limits (shrink size until they fit) ---------------------
        base = portfolio_greeks(account)
        g = cand.greeks
        lim_delta = cfg.max_net_delta_pct_equity * equity
        lim_theta = cfg.max_daily_theta_pct_equity * equity
        lim_vega = cfg.max_vega_pct_equity * equity

        def after(n: int) -> PortfolioGreeks:
            return PortfolioGreeks(
                delta_dollars=base.delta_dollars + g.delta_dollars * n,
                gamma=base.gamma + g.gamma * n,
                theta_usd_per_day=base.theta_usd_per_day + g.theta_usd_per_day * n,
                vega_usd_per_vol_pt=base.vega_usd_per_vol_pt + g.vega_usd_per_vol_pt * n,
            )

        def fits(pg: PortfolioGreeks) -> bool:
            return (abs(pg.delta_dollars) <= lim_delta and -pg.theta_usd_per_day <= lim_theta
                    and abs(pg.vega_usd_per_vol_pt) <= lim_vega)

        requested = contracts
        while contracts > 0 and not fits(after(contracts)):
            contracts -= 1
        if contracts < requested:
            meta.reasoning.append(f"Greek limits reduced size {requested} -> {contracts}")
        pg_after = after(contracts)
        checks += [
            RiskCheck(name="position_size", passed=contracts >= 1, value=contracts, limit=">=1",
                      detail="Kelly <= 0, risk budget below one unit, or Greek limits leave no room"),
            RiskCheck(name="net_delta", passed=abs(pg_after.delta_dollars) <= lim_delta,
                      value=round(pg_after.delta_dollars, 2), limit=round(lim_delta, 2)),
            RiskCheck(name="daily_theta", passed=-pg_after.theta_usd_per_day <= lim_theta,
                      value=round(pg_after.theta_usd_per_day, 2), limit=round(-lim_theta, 2)),
            RiskCheck(name="net_vega", passed=abs(pg_after.vega_usd_per_vol_pt) <= lim_vega,
                      value=round(pg_after.vega_usd_per_vol_pt, 2), limit=round(lim_vega, 2)),
        ]
        capital = contracts * max_loss_unit
        checks.append(RiskCheck(name="buying_power", passed=capital <= account.buying_power,
                                value=round(capital, 2), limit=round(account.buying_power, 2)))
        risk_pct = capital / equity if equity > 0 else math.inf
        checks.append(RiskCheck(name="risk_per_trade", passed=risk_pct <= cfg.max_risk_per_trade_pct + 1e-12,
                                value=round(risk_pct, 5), limit=cfg.max_risk_per_trade_pct))

        failed = [c for c in checks if not c.passed]
        verdict = Verdict.VETOED if failed else Verdict.APPROVED
        stop, target = (self._exits(cand, vol) if verdict is Verdict.APPROVED else (None, None))
        meta.reasoning.append(f"{verdict.value}: " + ("; ".join(f"{c.name} failed ({c.value} vs {c.limit})"
                                                             for c in failed) or "all checks passed"))
        meta.latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        return RiskDecision(
            meta=meta, candidate_id=cand.id, ticker=cand.ticker, verdict=verdict,
            veto_reasons=[c.name for c in failed], contracts=contracts if verdict is Verdict.APPROVED else 0,
            capital_at_risk=round(capital, 2) if verdict is Verdict.APPROVED else 0.0,
            kelly_full=round(k_full, 6), kelly_applied=round(k_applied, 6),
            risk_pct_of_equity=round(risk_pct, 6) if math.isfinite(risk_pct) else 1.0,
            stop_loss=stop, take_profit=target, portfolio_after=pg_after if verdict is Verdict.APPROVED else None,
            checks=checks,
        )

    def _exits(self, cand: CandidateTrade, vol: VolatilityMetrics | None) -> tuple[ExitRule, ExitRule]:
        """Exit levels on the position's per-share net mark, plus an underlying guard."""
        ex = self.settings.risk.exits
        entry = cand.risk.net_debit / M  # >0 debit, <0 credit (per share)
        max_profit_sh = cand.risk.max_profit / M if math.isfinite(cand.risk.max_profit) else math.inf
        guard_dist = 0.75 * vol.expected_move_1sd if vol else 0.05 * cand.spot
        guard = cand.spot - guard_dist if cand.direction.sign > 0 else cand.spot + guard_dist
        if entry > 0:
            stop_mark = entry * (1 - ex.debit_stop_loss_pct)
            tp_mark = entry * (1 + ex.debit_take_profit_pct)
            if math.isfinite(max_profit_sh):  # can't exceed spread width; take 80% of max
                tp_mark = min(tp_mark, entry + 0.8 * max_profit_sh)
            stop = ExitRule(option_mark=round(stop_mark, 2), underlying_price=round(guard, 2),
                            description=f"sell to close if position mark <= {stop_mark:.2f} "
                                        f"(-{ex.debit_stop_loss_pct:.0%}) or underlying "
                                        f"{'<' if cand.direction.sign > 0 else '>'} {guard:.2f}")
            target = ExitRule(option_mark=round(tp_mark, 2),
                              description=f"sell to close if position mark >= {tp_mark:.2f}")
        else:
            credit = -entry
            width = credit + cand.risk.max_loss / M  # credit + max loss == spread width
            tp_mark = credit * (1 - ex.credit_take_profit_pct)
            stop_mark = min(credit * ex.credit_stop_loss_multiple, width)
            stop = ExitRule(option_mark=round(stop_mark, 2), underlying_price=round(guard, 2),
                            description=f"buy to close if spread costs >= {stop_mark:.2f} "
                                        f"({ex.credit_stop_loss_multiple:g}x credit) or underlying "
                                        f"{'<' if cand.direction.sign > 0 else '>'} {guard:.2f}")
            target = ExitRule(option_mark=round(tp_mark, 2),
                              description=f"buy to close at {tp_mark:.2f} "
                                          f"({ex.credit_take_profit_pct:.0%} of max profit captured)")
        return stop, target
