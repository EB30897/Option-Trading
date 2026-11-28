"""Candidate-structure construction from an option chain (pure functions, no I/O)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date

from config.settings import LiquidityCfg, QuantCfg
from core.schemas import Direction, OptionChain, OptionContract, OptionKind, StrategyType
from quant.options_math import Leg, bsm_greeks, implied_volatility


@dataclass(frozen=True, slots=True)
class PricedContract:
    contract: OptionContract
    iv: float
    delta: float

    @property
    def strike(self) -> float:
        return self.contract.strike


@dataclass(frozen=True, slots=True)
class Structure:
    strategy: StrategyType
    direction: Direction
    expiration: date
    legs: tuple[tuple[PricedContract, int], ...]  # (contract, signed qty)


def liquidity_reject_reason(c: OptionContract, cfg: LiquidityCfg) -> str | None:
    if c.bid <= 0 or c.ask <= 0 or c.ask < c.bid:
        return "no_two_sided_market"
    if c.spread_pct > cfg.max_spread_pct:
        return "wide_spread"
    if c.open_interest < cfg.min_open_interest:
        return "low_open_interest"
    if c.volume < cfg.min_volume:
        return "low_volume"
    return None


def price_chain(
    chain: OptionChain, T: float, r: float, q: float, liquidity: LiquidityCfg
) -> tuple[list[PricedContract], Counter[str]]:
    """Filter for liquidity, then re-solve IV from the mid with our own BSM inverter."""
    rejected: Counter[str] = Counter()
    priced: list[PricedContract] = []
    for c in chain.contracts:
        reason = liquidity_reject_reason(c, liquidity)
        if reason:
            rejected[reason] += 1
            continue
        iv = implied_volatility(c.mid, chain.spot, c.strike, T, r, c.kind.value, q)
        if iv is None or not (0.02 < iv < 3.0):
            rejected["iv_unsolvable"] += 1
            continue
        delta = bsm_greeks(chain.spot, c.strike, T, r, iv, c.kind.value, q).delta
        priced.append(PricedContract(c, iv, delta))
    return priced, rejected


def atm_iv(all_contracts: list[OptionContract], spot: float, T: float, r: float, q: float) -> float | None:
    """ATM IV = mean of call & put IV at the listed strike nearest spot (pre-liquidity-filter)."""
    if not all_contracts:
        return None
    k = min({c.strike for c in all_contracts}, key=lambda s: abs(s - spot))
    solved = [
        implied_volatility(c.mid, spot, k, T, r, c.kind.value, q)
        for c in all_contracts
        if c.strike == k and c.bid > 0
    ]
    ivs = [v for v in solved if v]
    return sum(ivs) / len(ivs) if ivs else None


def _nearest(options: list[PricedContract], target_strike: float, above: bool) -> PricedContract | None:
    pool = [o for o in options if (o.strike > target_strike - 1e-9 if above else o.strike < target_strike + 1e-9)]
    return min(pool, key=lambda o: abs(o.strike - target_strike)) if pool else None


def build_structures(priced: list[PricedContract], spot: float, expiration: date, cfg: QuantCfg) -> list[Structure]:
    calls = sorted((p for p in priced if p.contract.kind is OptionKind.CALL), key=lambda p: p.strike)
    puts = sorted((p for p in priced if p.contract.kind is OptionKind.PUT), key=lambda p: p.strike)
    lo, hi = cfg.long_leg_delta
    s_lo, s_hi = cfg.credit_short_leg_delta
    out: list[Structure] = []

    long_calls = [c for c in calls if lo <= c.delta <= hi]
    long_puts = [p for p in puts if lo <= -p.delta <= hi]
    short_calls = [c for c in calls if s_lo <= c.delta <= s_hi]
    short_puts = [p for p in puts if s_lo <= -p.delta <= s_hi]

    for c in long_calls:
        out.append(Structure(StrategyType.LONG_CALL, Direction.BULLISH, expiration, ((c, 1),)))
    for p in long_puts:
        out.append(Structure(StrategyType.LONG_PUT, Direction.BEARISH, expiration, ((p, 1),)))

    for width_pct in cfg.spread_width_pct:
        w = spot * width_pct
        for c in long_calls:
            short = _nearest([x for x in calls if x.strike > c.strike], c.strike + w, above=True)
            if short:
                out.append(Structure(StrategyType.BULL_CALL_DEBIT, Direction.BULLISH, expiration,
                                     ((c, 1), (short, -1))))
        for p in long_puts:
            short = _nearest([x for x in puts if x.strike < p.strike], p.strike - w, above=False)
            if short:
                out.append(Structure(StrategyType.BEAR_PUT_DEBIT, Direction.BEARISH, expiration,
                                     ((p, 1), (short, -1))))
        for sp in short_puts:
            wing = _nearest([x for x in puts if x.strike < sp.strike], sp.strike - w, above=False)
            if wing:
                out.append(Structure(StrategyType.BULL_PUT_CREDIT, Direction.BULLISH, expiration,
                                     ((sp, -1), (wing, 1))))
        for sc in short_calls:
            wing = _nearest([x for x in calls if x.strike > sc.strike], sc.strike + w, above=True)
            if wing:
                out.append(Structure(StrategyType.BEAR_CALL_CREDIT, Direction.BEARISH, expiration,
                                     ((sc, -1), (wing, 1))))

    # Different width targets can snap to the same strikes; de-duplicate.
    seen: set[tuple[object, ...]] = set()
    unique = []
    for s in out:
        key = (s.strategy, tuple((pc.contract.symbol, q) for pc, q in s.legs))
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return unique


def fill_price(c: OptionContract, qty: int, slippage_frac: float) -> float:
    """Modelled fill: pay up from mid when buying, give up edge when selling."""
    half = (c.ask - c.bid) / 2.0
    return c.mid + slippage_frac * half if qty > 0 else max(c.mid - slippage_frac * half, 0.0)


def to_legs(s: Structure, slippage_frac: float) -> list[Leg]:
    return [
        Leg(kind=pc.contract.kind.value, strike=pc.strike, qty=q,
            premium=fill_price(pc.contract, q, slippage_frac), iv=pc.iv)
        for pc, q in s.legs
    ]
