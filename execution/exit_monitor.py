"""
Exit rules, evaluated on every streamed quote (tick level), with a snapshot fallback.

* ``exit_reason`` is the pure rule: stop-loss / underlying guard / take-profit, each
  armed on either the mid mark or the executable *natural* price (config).
* ``ExitMonitor`` keeps the latest bid/ask for every leg of every open position and
  the latest underlying prints. On each quote it re-evaluates the positions that
  quote touches. Two safety valves stop a bad print from dumping a position:
    - legs whose quote is older than ``max_quote_age_s`` are ignored (no decision);
    - a trigger must persist for ``confirm_ticks`` consecutive evaluations.
  When it fires, it hands back the natural price, so the exit order is marketable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from config.settings import ExitCfg
from core import clock
from core.schemas import Position, Quote
from execution.pricing import LegQuote, position_prices

_BULLISH = {"long_call", "bull_call_debit_spread", "bull_put_credit_spread"}


def exit_reason(pos: Position, mark: float, natural: float, spot: float | None, cfg: ExitCfg) -> str | None:
    """
    ``mark``/``natural`` follow the position's mark convention (debit: value,
    credit: cost to close). Returns a human-readable reason or ``None``.
    """
    debit = pos.entry_price > 0
    sl, tp = pos.stop_loss, pos.take_profit
    if sl:
        px = mark if cfg.stop_trigger == "mid" else natural
        if (debit and px <= sl.option_mark) or (not debit and px >= sl.option_mark):
            return f"stop-loss ({cfg.stop_trigger} {px:.2f} vs {sl.option_mark:.2f})"
        if sl.underlying_price is not None and spot is not None:
            bullish = pos.strategy.value in _BULLISH
            if (bullish and spot < sl.underlying_price) or (not bullish and spot > sl.underlying_price):
                return f"underlying guard (spot {spot:.2f} vs {sl.underlying_price:.2f})"
    if tp:
        px = mark if cfg.target_trigger == "mid" else natural
        if (debit and px >= tp.option_mark) or (not debit and px <= tp.option_mark):
            return f"take-profit ({cfg.target_trigger} {px:.2f} vs {tp.option_mark:.2f})"
    return None


def exit_limit(pos: Position, natural: float) -> float:
    """Marketable exit limit: sell debit positions at natural, buy back credits at natural."""
    return max(round(natural, 2), 0.01)


@dataclass
class ExitSignal:
    position: Position
    reason: str
    limit_price: float
    mark: float


@dataclass
class _Q:
    bid: float
    ask: float
    at: datetime


@dataclass
class ExitMonitor:
    cfg: ExitCfg
    quotes: dict[str, _Q] = field(default_factory=dict)
    spots: dict[str, tuple[float, datetime]] = field(default_factory=dict)
    _streak: dict[str, tuple[str, int]] = field(default_factory=dict)

    def update(self, q: Quote) -> None:
        at = q.timestamp or clock.now()
        if q.bid is not None and q.ask is not None and q.ask > 0 and q.ask >= q.bid >= 0:
            self.quotes[q.symbol] = _Q(q.bid, q.ask, at)
        else:
            self.spots[q.symbol] = (q.last, at)

    def _fresh_quotes(self, pos: Position, now: datetime) -> dict[str, LegQuote] | None:
        out: dict[str, LegQuote] = {}
        for leg in pos.legs:
            q = self.quotes.get(leg.occ_symbol)
            if q is None or (now - q.at).total_seconds() > self.cfg.max_quote_age_s:
                return None
            out[leg.occ_symbol] = LegQuote(q.bid, q.ask)
        return out

    def evaluate(self, positions: list[Position]) -> list[ExitSignal]:
        now = clock.now()
        signals: list[ExitSignal] = []
        for pos in positions:
            if pos.status != "open":
                self._streak.pop(pos.position_id, None)
                continue
            quotes = self._fresh_quotes(pos, now)
            if quotes is None:
                continue  # incomplete or stale: no decision either way
            prices = position_prices(pos, quotes)
            if prices is None:
                continue
            mark, natural = prices
            spot_entry = self.spots.get(pos.ticker)
            spot = spot_entry[0] if spot_entry and (now - spot_entry[1]).total_seconds() <= self.cfg.max_quote_age_s \
                else None
            reason = exit_reason(pos, mark, natural, spot, self.cfg)
            if reason is None:
                self._streak.pop(pos.position_id, None)
                continue
            kind = reason.split(" (")[0]
            prev_kind, count = self._streak.get(pos.position_id, ("", 0))
            count = count + 1 if prev_kind == kind else 1
            self._streak[pos.position_id] = (kind, count)
            if count >= self.cfg.confirm_ticks:
                self._streak.pop(pos.position_id, None)
                signals.append(ExitSignal(pos, reason, exit_limit(pos, natural), mark))
        return signals

    def symbols_for(self, positions: list[Position]) -> set[str]:
        return {leg.occ_symbol for p in positions for leg in p.legs} | {p.ticker for p in positions}
