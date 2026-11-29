"""Agent 3 - Options Quant & Math: deterministic pricing, Greeks, vol edge, EV ranking."""

from __future__ import annotations

import asyncio
import math
from collections import Counter
from datetime import date, datetime, time, timezone
from typing import Literal, Protocol

import numpy as np

from agents.base import BaseAgent
from config.settings import Settings
from core import clock
from core.schemas import (
    AgentMeta,
    AgentStatus,
    CandidateTrade,
    CommitteeState,
    GreeksSnapshot,
    LegSpec,
    OptionChain,
    QuantReport,
    RiskRewardMetrics,
    VolatilityMetrics,
)
from data_feeds.base import FundamentalsProvider, MarketDataProvider
from quant import options_math as om
from quant.smile import SmileFit, SmileTerminal, fit_smile
from quant.strategies import Structure, atm_iv, build_structures, price_chain, to_legs
from quant.vol_forecast import ShrunkForecast, build_forecaster

M = om.CONTRACT_MULTIPLIER


class IVHistoryStore(Protocol):
    async def get_iv_history(self, ticker: str, lookback_days: int) -> list[float]: ...
    async def record_iv(self, ticker: str, day: date, atm_iv: float) -> None: ...


def trading_days(T: float) -> int:
    return max(int(round(T * om.TRADING_DAYS)), 1)


def year_fraction(expiration: date, now: datetime) -> float:
    """ACT/365 to 16:00 ET (approximated as 20:00 UTC) on expiry day."""
    expiry_dt = datetime.combine(expiration, time(20, 0), tzinfo=timezone.utc)
    return max((expiry_dt - now).total_seconds() / 86400.0 / om.CALENDAR_DAYS, 1.0 / om.CALENDAR_DAYS)


class OptionsQuantAgent(BaseAgent[QuantReport]):
    name = "options_quant"

    def __init__(
        self,
        settings: Settings,
        market: MarketDataProvider,
        fundamentals: FundamentalsProvider,
        iv_store: IVHistoryStore | None = None,
    ) -> None:
        super().__init__(settings)
        self.market = market
        self.fundamentals = fundamentals
        self.iv_store = iv_store

    async def _run(self, state: CommitteeState, ticker: str, meta: AgentMeta) -> QuantReport:
        cfg = self.settings.quant
        r = self.settings.risk_free_rate
        now = clock.now()

        quote, bars, expirations, fund = await asyncio.gather(
            self.market.get_quote(ticker),
            self.market.get_daily_bars(ticker, max(cfg.forecast.lookback_days, 300)),
            self.market.get_expirations(ticker),
            self.fundamentals.get_fundamentals(ticker),
        )
        spot, q = quote.last, fund.dividend_yield
        closes = np.array([b.close for b in bars])
        hv = om.historical_volatility(closes, cfg.hv_window)

        in_range = [e for e in expirations if cfg.dte_min <= (e - now.date()).days <= cfg.dte_max]
        if not in_range:
            meta.status = AgentStatus.DEGRADED
            meta.reasoning.append(f"no expirations within {cfg.dte_min}-{cfg.dte_max} DTE")
            return self._empty(ticker, spot, meta)
        # Expiry nearest the target, plus its neighbour for a little term diversity.
        in_range.sort(key=lambda e: abs((e - now.date()).days - cfg.target_dte))
        chosen = sorted(in_range[:2])
        chains: list[OptionChain] = list(
            await asyncio.gather(*(self.market.get_option_chain(ticker, e) for e in chosen))
        )
        target_exp = in_range[0]

        # ---- Volatility context ---------------------------------------------------
        target_chain = chains[chosen.index(target_exp)]
        T_target = year_fraction(target_exp, now)
        iv_atm = atm_iv(target_chain.contracts, spot, T_target, r, q)
        if iv_atm is None:
            raise RuntimeError("could not solve ATM IV for target expiry")
        fc = cfg.forecast
        forecaster = build_forecaster(bars, iv_atm, hv, fc.method, fc.shrink_to_iv, fc.hv_weight,
                                      fc.min_obs, fc.rv_estimator)
        if forecaster.note:
            meta.status = AgentStatus.DEGRADED
            meta.reasoning.append(forecaster.note)
        vol = await self._vol_metrics(ticker, closes, hv, iv_atm, spot, T_target, now, meta, forecaster)

        # ---- Candidate generation and evaluation ------------------------------------
        # CPU-bound numerics run in a worker thread so this agent doesn't stall the
        # event loop (and the other agents' network I/O) while it crunches.
        evaluated, rejected, smiles = await asyncio.to_thread(
            self._evaluate_chains, ticker, chains, spot, r, q, vol, now, forecaster
        )
        target_smile = smiles.get(target_exp)
        if target_smile is not None:
            vol.smile_skew = round(target_smile.b, 5)
            vol.smile_rmse_vol = round(target_smile.rmse_vol, 5)

        # Keep the best N per direction so the orchestrator can pick the side.
        ranked: list[CandidateTrade] = []
        for direction in {c.direction for c in evaluated}:
            side = sorted((c for c in evaluated if c.direction == direction), key=lambda c: -c.quant_score)
            ranked.extend(side[: cfg.max_candidates_per_ticker])
        ranked.sort(key=lambda c: -c.quant_score)
        if cfg.use_american_fdm:
            await asyncio.to_thread(self._add_american_all, ranked, now, r, q)

        meta.reasoning.append(
            f"spot {spot:.2f}, HV{cfg.hv_window} {hv:.3f}, ATM IV {iv_atm:.3f} (IV/HV {vol.iv_hv_ratio:.2f}, "
            f"IVR {vol.iv_rank:.0f} via {vol.iv_history_source}); forecast vol {vol.forecast_vol:.3f} "
            f"({vol.forecast_method}, {fc.shrink_to_iv:.0%} shrink to IV); "
            f"smile {'fitted' if target_smile else 'flat fallback'}; "
            f"{len(evaluated)} structures passed, kept {len(ranked)}; rejections {dict(rejected)}"
        )
        return QuantReport(meta=meta, ticker=ticker, spot=spot, risk_free_rate=r, vol=vol,
                           candidates=ranked, rejected=dict(rejected))

    def _evaluate_chains(
        self, ticker: str, chains: list[OptionChain], spot: float, r: float, q: float,
        vol: VolatilityMetrics, now: datetime, forecaster: ShrunkForecast,
    ) -> tuple[list[CandidateTrade], Counter[str], dict[date, SmileFit]]:
        cfg = self.settings.quant
        rejected: Counter[str] = Counter()
        evaluated: list[CandidateTrade] = []
        smiles: dict[date, SmileFit] = {}
        for chain in chains:
            exp = chain.contracts[0].expiration if chain.contracts else None
            if exp is None:
                continue
            T = year_fraction(exp, now)
            priced, rej = price_chain(chain, T, r, q, cfg.liquidity)
            rejected.update(rej)
            fvol = forecaster.forecast(trading_days(T))
            smile = fit_smile(priced, spot, T, r, q, cfg.smile.min_points, cfg.smile.fit_width_sd) if cfg.smile.enabled else None
            mkt_dist = fc_dist = None
            if smile is not None:
                smiles[exp] = smile
                mkt_dist = SmileTerminal(smile, spot, T, r, q)
                if cfg.smile.forecast_shape == "market":
                    # Same smile shape, level rescaled so its ATM vol equals the forecast.
                    fc_dist = SmileTerminal(smile, spot, T, r, q, vol_scale=fvol / smile.atm_vol)
                # else: forecast stays lognormal at fvol (set inside analyze_strategy)
            for s in build_structures(priced, spot, exp, cfg):
                cand, reason = self._evaluate(ticker, s, spot, T, r, q, now, fvol, mkt_dist, fc_dist)
                if cand is None:
                    rejected[reason or "unknown"] += 1
                else:
                    evaluated.append(cand)
        return evaluated, rejected, smiles

    def _add_american_all(self, cands: list[CandidateTrade], now: datetime, r: float, q: float) -> None:
        for c in cands:
            self._add_american_values(c, T=year_fraction(c.expiration, now), r=r, q=q)

    async def _vol_metrics(
        self, ticker: str, closes: np.ndarray, hv: float, iv_atm: float, spot: float, T: float,
        now: datetime, meta: AgentMeta, forecaster: ShrunkForecast,
    ) -> VolatilityMetrics:
        cfg = self.settings.quant
        history = await self.market.get_atm_iv_history(ticker, 252)
        if self.iv_store is not None:
            await self.iv_store.record_iv(ticker, now.date(), iv_atm)
            if not history or len(history) < cfg.iv_history_min_obs:
                history = await self.iv_store.get_iv_history(ticker, 252)
        source: Literal["iv_history", "hv_proxy"] = "iv_history"
        if not history or len(history) < cfg.iv_history_min_obs:
            # Proxy: rank today's IV against a year of rolling realised vol. Labelled so
            # downstream agents (and you) know it is an approximation.
            history = list(om.rolling_historical_volatility(closes[-253:], cfg.hv_window))
            source = "hv_proxy"
            meta.reasoning.append("insufficient IV history: IV rank/percentile use rolling-HV proxy")
        return VolatilityMetrics(
            atm_iv=round(iv_atm, 5), hv_30=round(hv, 5), iv_hv_ratio=round(iv_atm / hv, 4),
            iv_rank=round(om.iv_rank(iv_atm, history), 2), iv_percentile=round(om.iv_percentile(iv_atm, history), 2),
            iv_history_source=source,
            forecast_vol=round(forecaster.forecast(trading_days(T)), 5),
            forecast_method=forecaster.method_used,
            expected_move_1sd=round(om.expected_move(spot, iv_atm, T), 4),
        )

    def _evaluate(
        self, ticker: str, s: Structure, spot: float, T: float, r: float, q: float, now: datetime,
        fvol: float, mkt_dist: SmileTerminal | None = None, fc_dist: SmileTerminal | None = None,
    ) -> tuple[CandidateTrade | None, str | None]:
        cfg = self.settings.quant
        legs = to_legs(s, cfg.slippage_frac_of_half_spread)
        debit = om.net_debit(legs)
        if abs(debit) < 0.05:
            return None, "negligible_premium"
        mkt_iv = float(np.mean([leg.iv for leg in legs if leg.iv]))
        rr = om.analyze_strategy(legs, spot, T, r, q, implied_vol=mkt_iv, forecast_vol=fvol,
                                 market_dist=mkt_dist, forecast_dist=fc_dist)
        pop_model: Literal["smile", "flat"] = "smile" if mkt_dist is not None else "flat"
        if not math.isfinite(rr.max_loss) or rr.max_loss >= 0:
            return None, "undefined_risk"
        max_loss = -rr.max_loss  # positive, per share
        ev_to_risk = rr.expected_value / max_loss
        if rr.pop_forecast < cfg.min_pop_forecast:
            return None, "low_pop"
        if ev_to_risk < cfg.min_ev_to_risk:
            return None, "negative_ev"

        g = om.position_greeks(legs, spot, T, r, q)
        theo = sum(leg.qty * float(om.bsm_price(spot, leg.strike, T, r, leg.iv or mkt_iv, leg.kind, q)) for leg in legs)
        avg_spread = float(np.mean([pc.contract.spread_pct for pc, _ in s.legs]))
        # Quant score in [0, 1]: EV per unit risk dominates, PoP stabilises, wide
        # markets are penalised (a proxy for exit cost not captured by entry slippage).
        ev_component = 0.5 * (1.0 + math.tanh(ev_to_risk / self.settings.scoring.ev_to_risk_scale))
        score = max(0.0, min(1.0, 0.6 * ev_component + 0.4 * rr.pop_forecast - 2.0 * avg_spread))

        leg_specs = [
            LegSpec(
                occ_symbol=pc.contract.symbol, kind=pc.contract.kind, strike=pc.strike,
                side="buy" if qty > 0 else "sell", ratio=abs(qty), bid=pc.contract.bid, ask=pc.contract.ask,
                mid=round(pc.contract.mid, 4), fill_price=round(leg.premium, 4), iv=round(pc.iv, 5),
                open_interest=pc.contract.open_interest, volume=pc.contract.volume,
                spread_pct=round(pc.contract.spread_pct, 5),
            )
            for (pc, qty), leg in zip(s.legs, legs)
        ]
        dte = (s.expiration - now.date()).days
        bes = ", ".join(f"{b:.2f}" for b in rr.breakevens)
        max_profit_usd = rr.max_profit * M if math.isfinite(rr.max_profit) else math.inf
        justification = [
            f"{s.strategy.value} {' / '.join(f'{ls.side} {ls.kind.value} {ls.strike:g}' for ls in leg_specs)} "
            f"exp {s.expiration} ({dte} DTE)",
            f"net {'debit' if debit > 0 else 'credit'} {abs(debit):.2f}/sh incl. slippage; "
            f"model fair value {abs(theo):.2f}/sh {'debit' if theo > 0 else 'credit'} at leg IVs",
            f"max loss ${max_loss * M:,.0f}, max profit "
            + ("unlimited" if not math.isfinite(max_profit_usd) else f"${max_profit_usd:,.0f}")
            + f", breakeven(s) {bes}",
            f"PoP {rr.pop_forecast:.1%} (forecast vol {fvol:.3f}) vs "
            f"{rr.pop_risk_neutral:.1%} market-implied ({pop_model} model, leg IV {mkt_iv:.3f})",
            f"EV ${rr.expected_value * M:+,.2f}/contract = {ev_to_risk:+.2%} of risk",
            f"Greeks/unit: delta {g.delta * M:+.1f}sh, theta ${g.theta * M:+.2f}/day, vega ${g.vega * M:+.2f}/vol-pt",
        ]
        cand = CandidateTrade(
            ticker=ticker, strategy=s.strategy, direction=s.direction, expiration=s.expiration, dte=dte,
            spot=spot, legs=leg_specs,
            greeks=GreeksSnapshot(
                delta=round(g.delta * M, 4), gamma=round(g.gamma * M, 6),
                theta_usd_per_day=round(g.theta * M, 4), vega_usd_per_vol_pt=round(g.vega * M, 4),
                rho_usd_per_pct=round(g.rho * M, 4), delta_dollars=round(g.delta * M * spot, 2),
            ),
            risk=RiskRewardMetrics(
                net_debit=round(debit * M, 2), max_profit=max_profit_usd, max_loss=round(max_loss * M, 2),
                breakevens=rr.breakevens, pop_risk_neutral=round(rr.pop_risk_neutral, 5),
                pop_forecast=round(rr.pop_forecast, 5), expected_value=round(rr.expected_value * M, 2),
                ev_to_risk=round(ev_to_risk, 5), expected_win=round(rr.expected_payoff_win * M, 2),
                expected_loss=round(rr.expected_payoff_loss * M, 2), theoretical_value_bsm=round(theo * M, 2),
                forecast_vol=round(fvol, 5), pop_model=pop_model,
            ),
            quant_score=round(score, 5),
            justification=justification,
        )
        return cand, None

    def _add_american_values(self, c: CandidateTrade, T: float, r: float, q: float) -> None:
        """Price each leg as American via Crank-Nicolson FDM (early-exercise premium)."""
        total = 0.0
        for leg in c.legs:
            res = om.american_price_fdm(c.spot, leg.strike, T, r, leg.iv, leg.kind.value, q,
                                        n_space=200, n_time=150)
            total += (1 if leg.side == "buy" else -1) * leg.ratio * res.price
        c.risk.theoretical_value_american = round(total * M, 2)
        c.risk.early_exercise_premium = round(total * M - c.risk.theoretical_value_bsm, 2)

    def _empty(self, ticker: str, spot: float, meta: AgentMeta) -> QuantReport:
        return QuantReport(meta=meta, ticker=ticker, spot=spot, risk_free_rate=self.settings.risk_free_rate,
                           vol=None, candidates=[], rejected={})

    def fallback(self, ticker: str, meta: AgentMeta) -> QuantReport:
        return self._empty(ticker, 0.0, meta)
