"""
SQLite audit trail: every agent output, candidate, risk decision, order and plan.

Payloads are stored as the exact Pydantic JSON the agents exchanged, so any run can be
replayed or re-scored offline (``json_extract`` works on every payload column).
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Sequence
from datetime import date, datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from core.schemas import CommitteeState, OrderRequest, OrderResult, TradePlan

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, as_of TEXT NOT NULL, mode TEXT NOT NULL, watchlist TEXT NOT NULL,
    vix REAL, account TEXT NOT NULL, config TEXT NOT NULL, plan TEXT, no_trade_reason TEXT
);
CREATE TABLE IF NOT EXISTS agent_outputs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, agent TEXT NOT NULL, ticker TEXT,
    status TEXT NOT NULL, latency_ms REAL, payload TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scored_candidates (
    run_id TEXT NOT NULL, candidate_id TEXT NOT NULL, ticker TEXT NOT NULL, strategy TEXT NOT NULL,
    direction TEXT NOT NULL, expiration TEXT NOT NULL, quant_score REAL, composite REAL, eligible INTEGER,
    ev_usd REAL, max_loss_usd REAL, pop REAL, payload TEXT NOT NULL, PRIMARY KEY (run_id, candidate_id)
);
CREATE TABLE IF NOT EXISTS risk_decisions (
    run_id TEXT NOT NULL, candidate_id TEXT NOT NULL, ticker TEXT NOT NULL, verdict TEXT NOT NULL,
    contracts INTEGER, capital_at_risk REAL, veto_reasons TEXT, payload TEXT NOT NULL,
    PRIMARY KEY (run_id, candidate_id)
);
CREATE TABLE IF NOT EXISTS orders (
    client_order_id TEXT PRIMARY KEY, run_id TEXT, broker TEXT, status TEXT, request TEXT, result TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS iv_history (
    ticker TEXT NOT NULL, day TEXT NOT NULL, atm_iv REAL NOT NULL, PRIMARY KEY (ticker, day)
);
CREATE INDEX IF NOT EXISTS ix_agent_outputs_run ON agent_outputs(run_id, agent);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AuditStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._lock = asyncio.Lock()

    async def _exec(self, sql: str, rows: Sequence[tuple[object, ...]]) -> None:
        def work() -> None:
            with self._conn:
                self._conn.executemany(sql, rows)

        async with self._lock:
            await asyncio.to_thread(work)

    async def _query(self, sql: str, params: tuple[object, ...]) -> list[tuple[object, ...]]:
        async with self._lock:
            return await asyncio.to_thread(lambda: self._conn.execute(sql, params).fetchall())

    # ---- committee runs --------------------------------------------------------------

    async def record_run(self, state: CommitteeState, config: BaseModel) -> None:
        plan = state.plan
        await self._exec(
            "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?)",
            [(state.run_id, state.as_of.isoformat(), plan.mode if plan else "paper",
              ",".join(state.watchlist), state.vix, state.account.model_dump_json(), config.model_dump_json(),
              plan.model_dump_json() if plan else None, plan.no_trade_reason if plan else None)],
        )
        agent_rows: list[tuple[object, ...]] = []
        cand_rows: list[tuple[object, ...]] = []
        for ts in state.tickers.values():
            for report in (ts.fundamental, ts.sentiment, ts.quant):
                if report is not None:
                    m = report.meta
                    agent_rows.append((state.run_id, m.agent, ts.ticker, m.status.value, m.latency_ms,
                                       report.model_dump_json(), _now()))
            for s in ts.scored:
                c = s.candidate
                cand_rows.append((state.run_id, c.id, c.ticker, c.strategy.value, c.direction.value,
                                  c.expiration.isoformat(), c.quant_score, s.composite, int(s.eligible),
                                  c.risk.expected_value, c.risk.max_loss, c.risk.pop_forecast, s.model_dump_json()))
        risk_rows = [(state.run_id, d.candidate_id, d.ticker, d.verdict.value, d.contracts, d.capital_at_risk,
                      ",".join(d.veto_reasons), d.model_dump_json()) for d in state.risk_decisions]
        if plan is not None:
            agent_rows.append((state.run_id, "chief_orchestrator", None, "ok", None, plan.model_dump_json(), _now()))
        if agent_rows:
            await self._exec("INSERT INTO agent_outputs (run_id, agent, ticker, status, latency_ms, payload, "
                             "created_at) VALUES (?,?,?,?,?,?,?)", agent_rows)
        if cand_rows:
            await self._exec("INSERT OR REPLACE INTO scored_candidates VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", cand_rows)
        if risk_rows:
            await self._exec("INSERT OR REPLACE INTO risk_decisions VALUES (?,?,?,?,?,?,?,?)", risk_rows)

    async def record_order(self, run_id: str | None, req: OrderRequest | None, res: OrderResult) -> None:
        await self._exec(
            "INSERT OR REPLACE INTO orders VALUES (?,?,?,?,?,?,?)",
            [(res.client_order_id, run_id, res.broker, res.status.value,
              req.model_dump_json() if req else None, res.model_dump_json(), _now())],
        )

    async def latest_plan(self) -> TradePlan | None:
        rows = await self._query("SELECT plan FROM runs WHERE plan IS NOT NULL ORDER BY as_of DESC LIMIT 1", ())
        return TradePlan.model_validate_json(str(rows[0][0])) if rows else None

    # ---- IV history (IVHistoryStore protocol) ------------------------------------------

    async def record_iv(self, ticker: str, day: date, atm_iv: float) -> None:
        await self._exec("INSERT OR REPLACE INTO iv_history VALUES (?,?,?)", [(ticker, day.isoformat(), atm_iv)])

    async def get_iv_history(self, ticker: str, lookback_days: int) -> list[float]:
        rows = await self._query(
            "SELECT atm_iv FROM iv_history WHERE ticker=? ORDER BY day DESC LIMIT ?", (ticker, lookback_days)
        )
        return [float(str(r[0])) for r in reversed(rows)]

    def close(self) -> None:
        self._conn.close()
