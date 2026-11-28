"""Common agent scaffolding: timing, timeouts, error isolation and audit metadata."""

from __future__ import annotations

import abc
import asyncio
import logging
import time
from typing import ClassVar, Generic, TypeVar

from pydantic import BaseModel

from config.settings import Settings
from core.schemas import AgentMeta, AgentStatus, CommitteeState

OutT = TypeVar("OutT", bound=BaseModel)


class BaseAgent(abc.ABC, Generic[OutT]):
    """
    A committee member with one narrow job and one output schema.

    ``run`` never raises: an exception or timeout yields the agent's neutral
    ``fallback`` output with ``meta.status == ERROR`` so that one failing data source
    can't take down the whole committee (and the failure is still audited).
    """

    name: ClassVar[str]

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.log = logging.getLogger(f"agent.{self.name}")

    async def run(self, state: CommitteeState, ticker: str) -> OutT:
        meta = AgentMeta(agent=self.name, ticker=ticker)
        t0 = time.perf_counter()
        try:
            out = await asyncio.wait_for(
                self._run(state, ticker, meta), timeout=self.settings.runtime.agent_timeout_s
            )
        except Exception as exc:  # noqa: BLE001 - isolation boundary by design
            self.log.warning("%s failed for %s: %r", self.name, ticker, exc)
            meta.status = AgentStatus.ERROR
            meta.error = f"{type(exc).__name__}: {exc}"
            out = self.fallback(ticker, meta)
        meta.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return out

    @abc.abstractmethod
    async def _run(self, state: CommitteeState, ticker: str, meta: AgentMeta) -> OutT: ...

    @abc.abstractmethod
    def fallback(self, ticker: str, meta: AgentMeta) -> OutT:
        """Neutral, non-actionable output used when the agent cannot complete."""


def lerp_score(value: float | None, anchors: tuple[float, float]) -> float | None:
    """Map ``value`` linearly so anchors[0] -> 0 and anchors[1] -> 100 (clipped)."""
    if value is None:
        return None
    lo, hi = anchors
    if hi == lo:
        return 50.0
    return float(min(100.0, max(0.0, (value - lo) / (hi - lo) * 100.0)))
