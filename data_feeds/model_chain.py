"""
Parametric option-chain model shared by the synthetic market and the backtester.

Every contract's quote is a pure function of (seed key, OCC symbol, spot, time, ATM IV),
so a streamed quote for one contract matches the full-chain snapshot exactly. This
avoids false stop-outs from two pricing paths disagreeing.

THIS IS A MODEL, NOT MARKET DATA. It prices off BSM with a parametric skew/smile and a
spread/OI model. Backtests built on it test the committee's *logic* and the
calibration of its vol forecast. They do not test real-world option pricing.
"""

from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass
from datetime import date, datetime, time, timezone

import numpy as np

from core.schemas import OptionContract, OptionKind
from quant.options_math import CALENDAR_DAYS, bsm_price

_OCC = re.compile(r"^(?P<root>[A-Z.]{1,6})(?P<date>\d{6})(?P<cp>[CP])(?P<strike>\d{8})$")


@dataclass(frozen=True)
class ChainModel:
    skew: float = -0.9  # d ln(sigma) / d ln(K/S)
    smile: float = 2.5  # curvature
    term_slope: float = 0.08
    base_spread_pct: float = 0.012
    spread_per_sd: float = 0.012
    spread_noise_pct: float = 0.02
    illiquid_frac: float = 0.08
    strikes_each_side: int = 25


def occ_symbol(root: str, expiration: date, kind: OptionKind, strike: float) -> str:
    cp = "C" if kind is OptionKind.CALL else "P"
    return f"{root}{expiration:%y%m%d}{cp}{int(round(strike * 1000)):08d}"


def parse_occ(symbol: str) -> tuple[str, date, OptionKind, float] | None:
    m = _OCC.match(symbol)
    if not m:
        return None
    d = m.group("date")
    exp = date(2000 + int(d[:2]), int(d[2:4]), int(d[4:6]))
    kind = OptionKind.CALL if m.group("cp") == "C" else OptionKind.PUT
    return m.group("root"), exp, kind, int(m.group("strike")) / 1000.0


def strike_step(spot: float) -> float:
    for limit, step in ((25, 0.5), (100, 1.0), (250, 2.5), (500, 5.0)):
        if spot < limit:
            return step
    return 10.0


def year_fraction(expiration: date, now: datetime) -> float:
    expiry_dt = datetime.combine(expiration, time(20, 0), tzinfo=timezone.utc)
    return max((expiry_dt - now).total_seconds() / 86400 / CALENDAR_DAYS, 1 / CALENDAR_DAYS)


def model_iv(atm_iv: float, spot: float, strike: float, T: float, cm: ChainModel) -> float:
    m = math.log(strike / spot)
    term = 1.0 + cm.term_slope * math.log(max(T * 12, 0.25))
    return max(atm_iv * term * (1 + cm.skew * m + cm.smile * m * m), 0.05)


def _rng(*parts: object) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32("|".join(str(p) for p in parts).encode()))


def model_contract(
    root: str, expiration: date, kind: OptionKind, strike: float, spot: float, now: datetime,
    r: float, atm_iv: float, key: str, cm: ChainModel = ChainModel(),
) -> OptionContract | None:
    T = year_fraction(expiration, now)
    iv = model_iv(atm_iv, spot, strike, T, cm)
    fair = float(bsm_price(spot, strike, T, r, iv, "call" if kind is OptionKind.CALL else "put"))
    symbol = occ_symbol(root, expiration, kind, strike)
    rng = _rng(key, symbol)  # per-contract, order-independent
    moneyness = abs(math.log(strike / spot)) / max(atm_iv * math.sqrt(T), 1e-3)
    spread_pct = cm.base_spread_pct + cm.spread_per_sd * moneyness + float(rng.uniform(0, cm.spread_noise_pct))
    if rng.random() < cm.illiquid_frac:
        spread_pct *= 4
    half = max(0.01, fair * spread_pct / 2)
    bid, ask = max(round(fair - half, 2), 0.0), round(fair + half, 2)
    if ask <= 0.01:
        return None
    oi = int(max(0, rng.lognormal(8.0 - 0.9 * moneyness, 0.8)))
    return OptionContract(
        symbol=symbol, underlying=root, kind=kind, strike=round(strike, 2), expiration=expiration, bid=bid,
        ask=ask, last=round(fair, 2), volume=int(max(0, oi * rng.uniform(0.05, 0.6))), open_interest=oi,
        vendor_iv=round(iv, 4),
    )


def model_chain(
    root: str, expiration: date, spot: float, now: datetime, r: float, atm_iv: float, key: str,
    cm: ChainModel = ChainModel(),
) -> list[OptionContract]:
    step = strike_step(spot)
    center = round(spot / step) * step
    out: list[OptionContract] = []
    for i in range(-cm.strikes_each_side, cm.strikes_each_side + 1):
        k = center + i * step
        if k <= 0:
            continue
        for kind in (OptionKind.CALL, OptionKind.PUT):
            c = model_contract(root, expiration, kind, k, spot, now, r, atm_iv, key, cm)
            if c is not None:
                out.append(c)
    return out
