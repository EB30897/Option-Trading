"""Exit rules for stock positions (pure; shared by live monitoring and the backtest)."""

from __future__ import annotations

from datetime import date

from config.settings import StockRiskCfg
from core.equity_schemas import StockPosition
from quant.equity_signals import update_trailing_stop


def ratchet(pos: StockPosition, price: float, cfg: StockRiskCfg) -> None:
    """Record a new high and move the trailing stop up (never down)."""
    if price > pos.highest_close:
        pos.highest_close = price
    pos.stop = update_trailing_stop(pos.stop, pos.highest_close, pos.atr_at_entry, cfg.trailing_atr_multiple)


def exit_reason(pos: StockPosition, price: float, today: date, cfg: StockRiskCfg) -> str | None:
    if price <= pos.stop:
        kind = "trailing stop" if pos.stop > pos.entry_price - cfg.stop_atr_multiple * pos.atr_at_entry + 0.005 else "stop-loss"
        return f"{kind} ({price:.2f} <= {pos.stop:.2f})"
    if pos.target is not None and price >= pos.target:
        return f"take-profit ({price:.2f} >= {pos.target:.2f})"
    held = (today - pos.opened_at.date()).days
    if held >= cfg.max_hold_days:
        return f"time stop ({held} days held)"
    return None
