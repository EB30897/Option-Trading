"""Net strategy prices from leg quotes: mid, and natural (what crossing the spread costs)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from math import gcd
from functools import reduce

from core.schemas import OrderRequest, Position


@dataclass(frozen=True, slots=True)
class LegQuote:
    bid: float
    ask: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0


# Fetch current bid/ask for a set of OCC symbols. Missing symbols are simply absent.
QuoteSource = Callable[[list[str]], Awaitable[dict[str, LegQuote]]]


def order_units(order: OrderRequest) -> int:
    return reduce(gcd, (leg.quantity for leg in order.legs))


def order_prices(order: OrderRequest, quotes: Mapping[str, LegQuote]) -> tuple[float, float] | None:
    """
    (mid, natural) per strategy unit, in the order's own price_effect terms:
    a debit order's price is what you pay; a credit order's is what you receive.
    Natural = buy at the ask, sell at the bid. ``None`` if any leg is unquoted.
    """
    units = order_units(order)
    mid = nat = 0.0  # signed net debit
    for leg in order.legs:
        q = quotes.get(leg.occ_symbol)
        if q is None or q.ask <= 0:
            return None
        ratio = leg.quantity / units
        if leg.side == "buy":
            mid += ratio * q.mid
            nat += ratio * q.ask
        else:
            mid -= ratio * q.mid
            nat -= ratio * q.bid
    if order.price_effect == "debit":
        return mid, nat
    return -mid, -nat


def position_prices(pos: Position, quotes: Mapping[str, LegQuote]) -> tuple[float, float] | None:
    """
    (mark, natural exit) per share, in the position's mark convention:
    debit positions -> liquidation value (natural = sell longs at bid, buy shorts at ask);
    credit positions -> cost to close (natural = buy shorts at ask, sell longs at bid).
    """
    value_mid = value_nat = 0.0
    for leg in pos.legs:
        q = quotes.get(leg.occ_symbol)
        if q is None or q.ask <= 0:
            return None
        if leg.side == "buy":
            value_mid += leg.ratio * q.mid
            value_nat += leg.ratio * q.bid
        else:
            value_mid -= leg.ratio * q.mid
            value_nat -= leg.ratio * q.ask
    if pos.entry_price > 0:
        return value_mid, value_nat
    return -value_mid, -value_nat
