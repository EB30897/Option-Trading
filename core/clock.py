"""
Injectable clock so the same agent code runs live and in point-in-time backtests.

``now()`` returns the real UTC time unless a backtest has frozen it with
``frozen(dt)``. The override is a ContextVar, so it follows asyncio tasks and
``asyncio.to_thread`` calls created inside the ``with`` block and never leaks into
concurrent live code.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date, datetime, timezone

_override: ContextVar[datetime | None] = ContextVar("clock_override", default=None)


def now() -> datetime:
    return _override.get() or datetime.now(timezone.utc)


def today() -> date:
    return now().date()


def is_frozen() -> bool:
    return _override.get() is not None


@contextmanager
def frozen(at: datetime) -> Iterator[None]:
    if at.tzinfo is None:
        raise ValueError("frozen() needs a timezone-aware datetime")
    token = _override.set(at)
    try:
        yield
    finally:
        _override.reset(token)
