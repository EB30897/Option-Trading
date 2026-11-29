"""
SQLite audit trail: every agent output, candidate, risk decision, order and plan.

Payloads are stored as the exact Pydantic JSON the agents exchanged, so any run can be
replayed or re-scored offline (``json_extract`` works on every payload column).
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Sequence
from datetime import date, datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from core import clock
from core.schemas import CatalystType, CommitteeState, OrderRequest, OrderResult, ScoredCandidate, TradePlan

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
CREATE TABLE IF NOT EXISTS outcomes (
    candidate_id TEXT NOT NULL, source TEXT NOT NULL, ticker TEXT NOT NULL, as_of TEXT NOT NULL,
    expiration TEXT NOT NULL, predicted_ev REAL, realized_pnl REAL, predicted_pop REAL, payload TEXT NOT NULL,
    PRIMARY KEY (candidate_id, source)
);
CREATE TABLE IF NOT EXISTS llm_labels (
    news_id TEXT PRIMARY KEY, catalyst TEXT NOT NULL, impact REAL NOT NULL, polarity REAL NOT NULL,
    model TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS llm_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT, day TEXT NOT NULL, requests INTEGER NOT NULL, headlines INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, cost_usd REAL NOT NULL, model TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL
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

    async def record_equity_run(self, state: BaseModel, config: BaseModel) -> None:
        """Stock-mode run: plan, account and every agent's output (same tables as options runs)."""
        from core.equity_schemas import EquityState

        assert isinstance(state, EquityState)
        plan = state.plan
        await self._exec("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?)",
                         [(state.run_id, state.as_of.isoformat(), f"stocks-{plan.mode if plan else 'paper'}",
                           ",".join(state.watchlist), state.vix, state.account.model_dump_json(), config.model_dump_json(),
                           plan.model_dump_json() if plan else None, plan.no_trade_reason if plan else None)])
        rows: list[tuple[object, ...]] = []
        for ts in state.tickers.values():
            for report in (ts.fundamental, ts.sentiment, ts.filings, ts.equity):
                if report is not None:
                    m = report.meta
                    rows.append((state.run_id, m.agent, ts.ticker, m.status.value, m.latency_ms,
                                 report.model_dump_json(), _now()))
        if plan is not None:
            rows.append((state.run_id, "equity_chief", None, "ok", None, plan.model_dump_json(), _now()))
        if rows:
            await self._exec("INSERT INTO agent_outputs (run_id, agent, ticker, status, latency_ms, payload, created_at) "
                             "VALUES (?,?,?,?,?,?,?)", rows)

    async def record_order(self, run_id: str | None, req: OrderRequest | None, res: OrderResult) -> None:
        await self._exec(
            "INSERT OR REPLACE INTO orders VALUES (?,?,?,?,?,?,?)",
            [(res.client_order_id, run_id, res.broker, res.status.value,
              req.model_dump_json() if req else None, res.model_dump_json(), _now())],
        )

    # ---- LLM label cache + usage ledger (llm.claude.LabelCache protocol) -----------------

    async def get_llm_labels(self, news_ids: list[str]) -> dict[str, tuple[CatalystType, float, float]]:
        if not news_ids:
            return {}
        marks = ",".join("?" * len(news_ids))
        rows = await self._query(f"SELECT news_id, catalyst, impact, polarity FROM llm_labels WHERE news_id IN ({marks})",
                                 tuple(news_ids))
        return {str(r[0]): (CatalystType(str(r[1])), float(str(r[2])), float(str(r[3]))) for r in rows}

    async def put_llm_labels(self, labels: dict[str, tuple[CatalystType, float, float]], model: str) -> None:
        await self._exec("INSERT OR REPLACE INTO llm_labels VALUES (?,?,?,?,?,?)",
                         [(k, c.value, i, p, model, _now()) for k, (c, i, p) in labels.items()])

    async def llm_usage_today(self) -> tuple[int, int, float]:
        rows = await self._query("SELECT COALESCE(SUM(requests),0), COALESCE(SUM(headlines),0), "
                                 "COALESCE(SUM(cost_usd),0) FROM llm_usage WHERE day = ?", (clock.today().isoformat(),))
        r = rows[0]
        return int(str(r[0])), int(str(r[1])), float(str(r[2]))

    async def record_llm_usage(self, requests: int, headlines: int, input_tokens: int, output_tokens: int,
                               cost_usd: float, model: str) -> None:
        await self._exec("INSERT INTO llm_usage (day, requests, headlines, input_tokens, output_tokens, cost_usd, "
                         "model, created_at) VALUES (?,?,?,?,?,?,?,?)",
                         [(clock.today().isoformat(), requests, headlines, input_tokens, output_tokens,
                           round(cost_usd, 6), model, _now())])

    async def record_event(self, kind: str, payload: dict[str, object]) -> None:
        await self._exec("INSERT INTO events (kind, payload, created_at) VALUES (?,?,?)",
                         [(kind, json.dumps(payload, default=str), _now())])

    async def latest_plan(self) -> TradePlan | None:
        rows = await self._query("SELECT plan FROM runs WHERE plan IS NOT NULL ORDER BY as_of DESC LIMIT 1", ())
        return TradePlan.model_validate_json(str(rows[0][0])) if rows else None

    # ---- backtest replay ----------------------------------------------------------------

    async def scored_for_replay(self, scope: str, before: date) -> list[tuple[ScoredCandidate, date]]:
        """Scored candidates whose expiry is before ``before``. scope: all | approved | executed."""
        base = ("SELECT s.payload, r.as_of FROM scored_candidates s JOIN runs r ON r.run_id = s.run_id "
                "WHERE s.expiration < ?")
        if scope == "approved":
            base += (" AND EXISTS (SELECT 1 FROM risk_decisions d WHERE d.run_id = s.run_id "
                     "AND d.candidate_id = s.candidate_id AND d.verdict = 'APPROVED')")
        elif scope == "executed":
            base += (" AND EXISTS (SELECT 1 FROM orders o WHERE o.run_id = s.run_id "
                     "AND json_extract(o.request, '$.candidate_id') = s.candidate_id "
                     "AND o.status IN ('filled', 'accepted'))")
        elif scope != "all":
            raise ValueError(f"unknown scope {scope!r}")
        rows = await self._query(base + " ORDER BY r.as_of", (before.isoformat(),))
        return [(ScoredCandidate.model_validate_json(str(p)), datetime.fromisoformat(str(a)).date())
                for p, a in rows]

    async def record_outcomes(self, outcomes: Sequence[BaseModel]) -> None:
        rows = []
        for o in outcomes:
            d = o.model_dump(mode="json")
            rows.append((d["candidate_id"], d["source"], d["ticker"], d["as_of"], d["expiration"],
                         d["predicted_ev"], d["realized_pnl"], d["predicted_pop"], o.model_dump_json()))
        if rows:
            await self._exec("INSERT OR REPLACE INTO outcomes VALUES (?,?,?,?,?,?,?,?,?)", rows)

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
