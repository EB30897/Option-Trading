"""
Day-by-day portfolio engine shared by the backtest, the simulator and the forward paper record.

One ``step`` handles one completed trading day, in this order:
  1. Orders queued yesterday fill at today's OPEN (plus slippage, commission and currency cost).
  2. Open positions are checked against today's bar. A gap below the stop exits at the open;
     a low through the stop exits at the stop; then the target. If both the stop and the target
     are touched, the stop is assumed first (conservative). Then the trailing stop ratchets.
  3. Signals from today's close queue orders for tomorrow, best composite score first.

Nothing in a step can see a later day. Long-only, whole shares, cash account: it never borrows.
The state is a plain Pydantic model, so the paper record can be saved and resumed exactly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date

from pydantic import BaseModel, Field

from config.settings import StocksCfg
from core.schemas import Bar
from quant.equity_signals import position_size, trade_levels, update_trailing_stop

NO_DATA_DAYS = 5  # sessions without a bar before a holding is closed at its last price


class Costs(BaseModel):
    """Trading frictions. ``fx_bps`` applies to every buy and sell (0 if you hold US dollars)."""

    commission: float = 1.0
    slippage_bps: float = 5.0
    fx_bps: float = 0.0

    @property
    def side(self) -> float:
        return (self.slippage_bps + self.fx_bps) / 10_000


class Candidate(BaseModel):
    ticker: str
    score: float
    atr: float


class Holding(BaseModel):
    ticker: str
    shares: int
    entry_day: date
    entry: float  # effective price paid, including slippage and currency cost
    stop: float
    target: float | None
    highest_close: float
    atr: float
    risk0: float  # initial risk per share
    last: float  # last seen close
    missing: int = 0


class Trade(BaseModel):
    ticker: str
    entry_day: date
    entry: float
    exit_day: date
    exit: float
    shares: int
    reason: str
    pnl: float  # net of all costs
    r_multiple: float  # pnl / initial risk


class EngineState(BaseModel):
    cash: float
    last_day: date | None = None
    holdings: dict[str, Holding] = Field(default_factory=dict)
    pending: list[Candidate] = Field(default_factory=list)
    trades: list[Trade] = Field(default_factory=list)
    curve: list[tuple[date, float]] = Field(default_factory=list)  # equity at each close
    invested: list[float] = Field(default_factory=list)  # fraction of equity in shares

    @property
    def equity(self) -> float:
        return self.cash + sum(h.shares * h.last for h in self.holdings.values())


class Engine:
    def __init__(self, cfg: StocksCfg, costs: Costs, state: EngineState | None = None) -> None:
        self.cfg = cfg
        self.costs = costs
        self.state = state or EngineState(cash=cfg.starting_cash)

    def _close(self, h: Holding, price: float, day: date, reason: str) -> None:
        s = self.state
        px = price * (1 - self.costs.side)
        s.cash += px * h.shares - self.costs.commission
        pnl = (px - h.entry) * h.shares - 2 * self.costs.commission
        risk = h.risk0 * h.shares
        s.trades.append(Trade(ticker=h.ticker, entry_day=h.entry_day, entry=h.entry, exit_day=day, exit=px,
                              shares=h.shares, reason=reason, pnl=round(pnl, 2),
                              r_multiple=round(pnl / risk, 3) if risk > 0 else 0.0))
        del s.holdings[h.ticker]

    def _fill(self, day: date, bars: Mapping[str, Bar]) -> None:
        s, r = self.state, self.cfg.risk
        bought = 0
        for c in s.pending:
            b = bars.get(c.ticker)
            if b is None or c.ticker in s.holdings:
                continue
            if len(s.holdings) >= r.max_positions or bought >= r.max_trades_per_day:
                break
            try:
                stop, target = trade_levels(b.open, c.atr, r.stop_atr_multiple, r.take_profit_r)
            except ValueError:
                continue
            px = b.open * (1 + self.costs.side)
            # Value holdings at today's open where there is one: the close is not known yet.
            equity = s.cash + sum(h.shares * (bars[t].open if t in bars else h.last) for t, h in s.holdings.items())
            shares, _ = position_size(equity, s.cash, px, stop, r.risk_per_trade_pct, r.max_position_pct,
                                      r.cash_reserve_pct, self.costs.commission)
            if shares < 1:
                continue
            s.cash -= shares * px + self.costs.commission
            s.holdings[c.ticker] = Holding(ticker=c.ticker, shares=shares, entry_day=day, entry=px, stop=stop,
                                           target=target, highest_close=b.open, atr=c.atr, risk0=px - stop, last=b.open)
            bought += 1
        s.pending = []

    def _exits(self, day: date, bars: Mapping[str, Bar]) -> None:
        r = self.cfg.risk
        for h in list(self.state.holdings.values()):
            b = bars.get(h.ticker)
            if b is None:
                h.missing += 1
                if h.missing >= NO_DATA_DAYS:
                    self._close(h, h.last, day, "delisted or no data")
                continue
            h.missing = 0
            px: float | None = None
            why = ""
            if b.open <= h.stop:
                px, why = b.open, "gap through stop"
            elif b.low <= h.stop:
                px, why = h.stop, "stop"
            elif h.target is not None and b.open >= h.target:
                px, why = b.open, "gap through target"
            elif h.target is not None and b.high >= h.target:
                px, why = h.target, "target"
            elif (day - h.entry_day).days >= r.max_hold_days:
                px, why = b.close, "time stop"
            h.last = b.close
            if px is not None:
                self._close(h, px, day, why)
            else:
                h.highest_close = max(h.highest_close, b.close)
                h.stop = update_trailing_stop(h.stop, h.highest_close, h.atr, r.trailing_atr_multiple)

    def step(self, day: date, bars: Mapping[str, Bar], candidates: Sequence[Candidate], halt_buys: bool = False) -> None:
        """Advance one completed day. ``candidates`` are today's closing signals; ``halt_buys`` queues none."""
        s = self.state
        if s.last_day is not None and day <= s.last_day:
            raise ValueError(f"{day} was already processed (last day {s.last_day})")
        self._fill(day, bars)
        self._exits(day, bars)
        if not halt_buys:
            ranked = sorted((c for c in candidates if c.ticker not in s.holdings), key=lambda c: (-c.score, c.ticker))
            s.pending = ranked[: self.cfg.risk.max_trades_per_day]
        eq = s.equity
        s.curve.append((day, round(eq, 2)))
        s.invested.append(round(1 - s.cash / eq, 4) if eq > 0 else 0.0)
        s.last_day = day
