"""
Options Committee - multi-agent orchestrator entry point.

    python main.py                 # one committee cycle, paper orders submitted
    python main.py --no-submit     # one cycle, plan only (dry run)
    python main.py --live          # stream quotes, re-evaluate, monitor exits
    python main.py --tickers AAPL NVDA --json

Per cycle:
  1. Snapshot account + VIX, build the shared CommitteeState blackboard.
  2. For every ticker, concurrently:  Fundamental | News/Sentiment | Options Quant.
     (tickers are themselves processed in parallel under a semaphore)
  3. Chief Orchestrator scores + resolves conflicts, then walks candidates through
     the Risk Manager (veto power, sizing, Greek limits, circuit breakers).
  4. Approved orders go to the broker (paper by default); everything is audited.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import math
import signal
import sys
from datetime import date, datetime, timezone
from pathlib import Path

from agents.fundamental import FundamentalAnalystAgent
from agents.orchestrator import ChiefOrchestratorAgent, open_position_from_entry
from agents.quant_agent import OptionsQuantAgent
from agents.risk import RiskManagerAgent
from agents.sentiment import NewsSentimentAgent
from config.settings import Settings, load_settings
from core.schemas import (
    CommitteeState,
    OrderResult,
    OrderStatus,
    Position,
    TickerState,
    TradePlan,
)
from data_feeds.factory import DataFeeds, build_feeds
from execution.base import Broker, PositionLedger
from quant.options_math import CONTRACT_MULTIPLIER as M
from storage.audit import AuditStore

log = logging.getLogger("committee")


def build_broker(settings: Settings) -> Broker:
    ledger_path = settings.storage.sqlite_path.parent / f"ledger_{settings.providers.broker}.json"
    ledger = PositionLedger(ledger_path, initial_cash=settings.runtime.account_equity_fallback)
    p = settings.providers
    if p.broker == "alpaca_paper":
        from execution.remote import AlpacaPaperBroker

        return AlpacaPaperBroker(p.alpaca, ledger)
    if p.broker == "tradier_sandbox":
        from execution.remote import TradierSandboxBroker

        return TradierSandboxBroker(p.tradier, ledger)
    from execution.paper import PaperBroker

    return PaperBroker(ledger)


class Committee:
    def __init__(self, settings: Settings, feeds: DataFeeds, broker: Broker, audit: AuditStore) -> None:
        self.settings = settings
        self.feeds = feeds
        self.broker = broker
        self.audit = audit
        llm = None
        if settings.llm.enabled:
            from llm.claude import HeadlineClassifier

            llm = HeadlineClassifier(settings.llm)
        self.fundamental = FundamentalAnalystAgent(settings, feeds.fundamentals)
        self.sentiment = NewsSentimentAgent(settings, feeds.news, feeds.macro, llm)
        self.quant = OptionsQuantAgent(settings, feeds.market, feeds.fundamentals, iv_store=audit)
        self.risk = RiskManagerAgent(settings)
        self.chief = ChiefOrchestratorAgent(settings, self.risk)
        self.last_spot: dict[str, float] = {}

    # ---- one committee cycle --------------------------------------------------------

    async def _vix(self) -> float | None:
        try:
            return (await self.feeds.market.get_quote(self.settings.vix_symbol)).last
        except Exception as exc:  # noqa: BLE001 - risk agent fails closed on None
            log.warning("VIX unavailable: %r", exc)
            return None

    async def analyze_ticker(self, state: CommitteeState, ticker: str, sem: asyncio.Semaphore) -> TickerState:
        async with sem:
            fund, sent, quant = await asyncio.gather(
                self.fundamental.run(state, ticker),
                self.sentiment.run(state, ticker),
                self.quant.run(state, ticker),
            )
        ts = TickerState(ticker=ticker, fundamental=fund, sentiment=sent, quant=quant)
        if quant.spot:
            self.last_spot[ticker] = quant.spot
        return ts

    def _trades_today(self) -> int:
        today = datetime.now(timezone.utc).date()
        return sum(1 for p in self.broker.ledger.data.positions if p.opened_at.date() == today)

    async def run_cycle(self, submit: bool, tickers: list[str] | None = None) -> CommitteeState:
        self.feeds.fundamentals.reset()
        account, vix = await asyncio.gather(self.broker.get_account(), self._vix())
        watchlist = tickers or self.settings.watchlist
        state = CommitteeState(watchlist=watchlist, vix=vix, account=account)

        sem = asyncio.Semaphore(self.settings.runtime.max_parallel_tickers)
        results = await asyncio.gather(*(self.analyze_ticker(state, t, sem) for t in watchlist))
        state.tickers = {ts.ticker: ts for ts in results}

        plan = self.chief.build_plan(state, trades_today=self._trades_today())
        if submit:
            await self._execute(plan)
        state.plan = plan
        await self.audit.record_run(state, self.settings)
        return state

    async def _execute(self, plan: TradePlan) -> None:
        for entry in plan.entries:
            if entry.order is None:
                continue
            try:
                result = await self.broker.submit(entry.order)
            except Exception as exc:  # noqa: BLE001 - record and continue
                result = OrderResult(client_order_id=entry.order.client_order_id, broker=self.broker.name,
                                     broker_order_id=None, status=OrderStatus.REJECTED,
                                     paper=self.broker.paper, message=f"{type(exc).__name__}: {exc}")
            entry.order_result = result
            await self.audit.record_order(plan.run_id, entry.order, result)
            if result.status in (OrderStatus.FILLED, OrderStatus.ACCEPTED):
                await self.broker.record_open(open_position_from_entry(entry, result.fill_price))

    # ---- position monitoring ----------------------------------------------------------

    async def position_mark(self, pos: Position) -> tuple[float, float]:
        """(per-share mark, spot). Debit positions: liquidation value; credit: cost to close."""
        expiry = pos.legs[0].occ_symbol  # all legs share the expiry in these structures
        chain = await self.feeds.market.get_option_chain(pos.ticker, _expiry_from_occ(expiry, pos.ticker))
        by_symbol = {c.symbol: c for c in chain.contracts}
        value = 0.0
        for leg in pos.legs:
            c = by_symbol.get(leg.occ_symbol)
            if c is None:
                raise LookupError(f"{leg.occ_symbol} missing from chain")
            value += (1 if leg.side == "buy" else -1) * leg.ratio * c.mid
        return (value if pos.entry_price > 0 else -value), chain.spot

    async def monitor_positions(self) -> list[OrderResult]:
        closed: list[OrderResult] = []
        marks: dict[str, float] = {}
        for pos in self.broker.ledger.open_positions():
            try:
                mark, spot = await self.position_mark(pos)
            except Exception as exc:  # noqa: BLE001
                log.warning("cannot mark %s %s: %r", pos.ticker, pos.position_id, exc)
                continue
            marks[pos.position_id] = mark
            reason = _exit_reason(pos, mark, spot)
            if reason:
                res = await self.broker.close(pos, mark, reason)
                await self.audit.record_order(None, None, res)
                log.info("EXIT %s %s: %s", pos.ticker, pos.strategy.value, res.message)
                closed.append(res)
        if marks:
            await self.broker.update_marks({k: v for k, v in marks.items()
                                            if any(p.position_id == k for p in self.broker.ledger.open_positions())})
        return closed

    # ---- real-time loop ---------------------------------------------------------------

    async def live(self, submit: bool) -> None:
        cfg = self.settings.live
        trigger = asyncio.Event()
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, stop.set)

        async def stream() -> None:
            async for q in self.feeds.market.stream_quotes(self.settings.watchlist):
                ref = self.last_spot.get(q.symbol)
                if ref and abs(q.last / ref - 1) >= cfg.reprice_trigger_pct:
                    log.info("%s moved %.2f%% since last evaluation -> re-run", q.symbol, (q.last / ref - 1) * 100)
                    self.last_spot[q.symbol] = q.last
                    trigger.set()

        async def evaluator() -> None:
            while not stop.is_set():
                state = await self.run_cycle(submit)
                print_plan(state)
                trigger.clear()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(trigger.wait(), timeout=cfg.reevaluate_every_s)

        async def monitor() -> None:
            while not stop.is_set():
                await self.monitor_positions()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=cfg.monitor_every_s)

        tasks = [asyncio.create_task(t()) for t in (stream, evaluator, monitor)]
        await stop.wait()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def _expiry_from_occ(occ: str, root: str) -> date:
    s = occ[len(root):len(root) + 6]
    return date(2000 + int(s[:2]), int(s[2:4]), int(s[4:6]))


def _exit_reason(pos: Position, mark: float, spot: float) -> str | None:
    debit = pos.entry_price > 0
    sl, tp = pos.stop_loss, pos.take_profit
    if sl:
        if (debit and mark <= sl.option_mark) or (not debit and mark >= sl.option_mark):
            return f"stop-loss (mark {mark:.2f} vs {sl.option_mark:.2f})"
        if sl.underlying_price is not None:
            bullish = pos.strategy.value in {"long_call", "bull_call_debit_spread", "bull_put_credit_spread"}
            if (bullish and spot < sl.underlying_price) or (not bullish and spot > sl.underlying_price):
                return f"underlying guard (spot {spot:.2f} vs {sl.underlying_price:.2f})"
    if tp and ((debit and mark >= tp.option_mark) or (not debit and mark <= tp.option_mark)):
        return f"take-profit (mark {mark:.2f} vs {tp.option_mark:.2f})"
    return None


# ---- console report -------------------------------------------------------------------


def _usd(x: float) -> str:
    return "unlimited" if not math.isfinite(x) else f"${x:,.0f}"


def print_plan(state: CommitteeState) -> None:
    plan = state.plan
    assert plan is not None
    a = state.account
    out = sys.stdout
    out.write("\n" + "=" * 96 + "\n")
    out.write(f" DAILY TRADE PLAN  run {plan.run_id[:8]}  {plan.as_of:%Y-%m-%d %H:%M UTC}  mode={plan.mode.upper()}\n")
    out.write(f" equity ${a.equity:,.0f}  drawdown {a.daily_drawdown_pct:.2%}  VIX {state.vix}  "
              f"candidates scored {plan.candidates_considered}\n")
    out.write("=" * 96 + "\n")
    out.write(f" {'ticker':<6} {'agent':<12} {'status':<9} summary\n")
    for ts in state.tickers.values():
        f, s, q = ts.fundamental, ts.sentiment, ts.quant
        if f:
            out.write(f" {ts.ticker:<6} {'fundamental':<12} {f.meta.status.value:<9} health {f.health_score:.0f} "
                      f"{f.fair_value_bias.value}, bias {f.directional_bias:+.2f}, earnings {f.next_earnings_date}\n")
        if s:
            out.write(f" {'':<6} {'sentiment':<12} {s.meta.status.value:<9} signal {s.effective_signal:+.2f} "
                      f"(pol {s.polarity:+.2f}) catalyst {s.dominant_catalyst.value if s.dominant_catalyst else '-'}"
                      f"{' STALE' if s.stale else ''}{' MACRO' if s.macro_risk_flag else ''}\n")
        if q and q.vol:
            v = q.vol
            out.write(f" {'':<6} {'quant':<12} {q.meta.status.value:<9} spot {q.spot:.2f} IV {v.atm_iv:.1%} "
                      f"HV {v.hv_30:.1%} IVR {v.iv_rank:.0f} ({v.iv_history_source}); "
                      f"{len(q.candidates)} candidates\n")
        elif q:
            out.write(f" {'':<6} {'quant':<12} {q.meta.status.value:<9} {q.meta.error or 'no candidates'}\n")
    out.write("-" * 96 + "\n")
    if not plan.entries:
        out.write(f" NO TRADE: {plan.no_trade_reason}\n")
    for e in plan.entries:
        c, r = e.scored.candidate, e.risk
        out.write(f" #{e.rank} {c.ticker} {c.strategy.value}  composite {e.scored.composite:+.3f}  "
                  f"{r.verdict.value} x{r.contracts}\n")
        for line in c.justification:
            out.write(f"    - {line}\n")
        out.write(f"    - factors: {json.dumps(e.scored.factor_scores)}\n")
        for note in e.scored.conflicts + e.scored.adjustments:
            out.write(f"    ! {note}\n")
        out.write(f"    - size: {r.contracts} units, capital at risk {_usd(r.capital_at_risk)} "
                  f"({r.risk_pct_of_equity:.2%} of equity; Kelly {r.kelly_full:.3f} -> {r.kelly_applied:.4f})\n")
        if r.stop_loss and r.take_profit:
            out.write(f"    - stop: {r.stop_loss.description}\n    - target: {r.take_profit.description}\n")
        if e.order:
            o = e.order
            legs = ", ".join(f"{leg.position_intent} {leg.quantity} {leg.occ_symbol}" for leg in o.legs)
            out.write(f"    > ORDER {o.price_effect} limit {o.limit_price:.2f} ({o.time_in_force}): {legs}\n")
        if e.order_result:
            out.write(f"    > {e.order_result.broker} {e.order_result.status.value}: {e.order_result.message}\n")
        out.write(f"    = EV {_usd(c.risk.expected_value * r.contracts)} total, "
                  f"max loss {_usd(c.risk.max_loss * r.contracts)}, "
                  f"max profit {_usd(c.risk.max_profit * r.contracts)}\n")
    if plan.vetoed:
        out.write("-" * 96 + "\n VETOED by Risk Manager:\n")
        for d in plan.vetoed[:8]:
            out.write(f"   {d.ticker} {d.candidate_id}: {', '.join(d.veto_reasons)}\n")
    out.write("=" * 96 + "\n")


async def amain(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    feeds = build_feeds(settings)
    audit = AuditStore(settings.storage.sqlite_path)
    broker = build_broker(settings)
    committee = Committee(settings, feeds, broker, audit)
    try:
        if args.live:
            await committee.live(submit=not args.no_submit)
            return 0
        await committee.monitor_positions()
        state = await committee.run_cycle(submit=not args.no_submit, tickers=args.tickers)
        if args.json:
            assert state.plan is not None
            print(state.plan.model_dump_json(indent=2))
        else:
            print_plan(state)
        return 0
    finally:
        await feeds.aclose()
        await broker.aclose()
        audit.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-agent options trading committee (paper by default)")
    p.add_argument("--config", type=Path, default=Path(__file__).parent / "config" / "config.yaml")
    p.add_argument("--live", action="store_true", help="stream quotes and re-evaluate continuously")
    p.add_argument("--no-submit", action="store_true", help="build the plan but do not send orders")
    p.add_argument("--tickers", nargs="+", type=str.upper, help="override the configured watchlist")
    p.add_argument("--json", action="store_true", help="print the TradePlan as JSON")
    p.add_argument("--log-level", default="WARNING")
    return p.parse_args(argv)


if __name__ == "__main__":
    ns = parse_args()
    logging.basicConfig(level=ns.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    raise SystemExit(asyncio.run(amain(ns)))
