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
from datetime import date
from pathlib import Path

from agents.fundamental import FundamentalAnalystAgent
from agents.orchestrator import ChiefOrchestratorAgent, open_position_from_entry
from agents.quant_agent import OptionsQuantAgent
from agents.risk import RiskManagerAgent
from agents.sentiment import NewsSentimentAgent
from config.settings import Settings, load_settings
from core import clock
from core.schemas import (
    CommitteeState,
    OrderResult,
    OrderStatus,
    Position,
    Quote,
    TickerState,
    TradePlan,
)
from data_feeds.base import MarketDataProvider
from data_feeds.factory import DataFeeds, build_feeds
from data_feeds.model_chain import parse_occ
from execution.base import Broker, PositionLedger
from execution.exit_monitor import ExitMonitor, exit_limit, exit_reason
from execution.pricing import LegQuote, QuoteSource, position_prices
from storage.audit import AuditStore

log = logging.getLogger("committee")


def chain_quote_source(market: MarketDataProvider) -> QuoteSource:
    """Snapshot bid/ask for OCC symbols by pulling the chains they belong to."""

    async def quotes(symbols: list[str]) -> dict[str, LegQuote]:
        groups: dict[tuple[str, date], set[str]] = {}
        for sym in symbols:
            parsed = parse_occ(sym)
            if parsed:
                groups.setdefault((parsed[0], parsed[1]), set()).add(sym)
        out: dict[str, LegQuote] = {}
        chains = await asyncio.gather(*(market.get_option_chain(root, exp) for root, exp in groups),
                                      return_exceptions=True)
        for (key, wanted), chain in zip(groups.items(), chains):
            if isinstance(chain, BaseException):
                log.warning("quote snapshot for %s %s failed: %r", key[0], key[1], chain)
                continue
            for c in chain.contracts:
                if c.symbol in wanted:
                    out[c.symbol] = LegQuote(c.bid, c.ask)
        return out

    return quotes


def build_broker(settings: Settings, quotes: QuoteSource) -> Broker:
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

    return PaperBroker(ledger, settings.execution.paper, quotes)


class Committee:
    def __init__(
        self, settings: Settings, feeds: DataFeeds, broker: Broker, audit: AuditStore,
        quotes: QuoteSource | None = None,
    ) -> None:
        self.settings = settings
        self.feeds = feeds
        self.broker = broker
        self.audit = audit
        self.quotes = quotes or chain_quote_source(feeds.market)
        self.exits = ExitMonitor(settings.risk.exits)
        self._symbols_dirty = asyncio.Event()
        llm = None
        if settings.llm.enabled:
            from llm.claude import HeadlineClassifier

            llm = HeadlineClassifier(settings.llm, cache=audit)
        self.filings = None
        self._edgar = None
        if settings.filings.enabled:
            from agents.filings import FilingsAgent, make_rag_briefer
            from rag.edgar import EdgarClient

            self._edgar = EdgarClient()
            self.filings = FilingsAgent(settings, self._edgar,
                                        make_rag_briefer(settings) if settings.filings.brief else None)
        self.fundamental = FundamentalAnalystAgent(settings, feeds.fundamentals)
        self.sentiment = NewsSentimentAgent(settings, feeds.news, feeds.macro, llm)
        self.quant = OptionsQuantAgent(settings, feeds.market, feeds.fundamentals, iv_store=audit)
        self.risk = RiskManagerAgent(settings)
        self.chief = ChiefOrchestratorAgent(settings, self.risk)
        self.last_spot: dict[str, float] = {}

    # ---- one committee cycle --------------------------------------------------------

    async def _index(self, symbol: str) -> float | None:
        try:
            return (await self.feeds.market.get_quote(symbol)).last
        except Exception as exc:  # noqa: BLE001 - risk agent fails closed on a missing VIX
            log.warning("%s unavailable: %r", symbol, exc)
            return None

    async def analyze_ticker(self, state: CommitteeState, ticker: str, sem: asyncio.Semaphore) -> TickerState:
        async with sem:
            fund, sent, quant, filings = await asyncio.gather(
                self.fundamental.run(state, ticker),
                self.sentiment.run(state, ticker),
                self.quant.run(state, ticker),
                self.filings.run(state, ticker) if self.filings else asyncio.sleep(0, result=None),
            )
        ts = TickerState(ticker=ticker, fundamental=fund, sentiment=sent, quant=quant, filings=filings)
        if quant.spot:
            self.last_spot[ticker] = quant.spot
        return ts

    def _trades_today(self) -> int:
        today = clock.today()
        filled = sum(1 for p in self.broker.ledger.data.positions if p.opened_at.date() == today)
        working = sum(1 for p in self.broker.ledger.data.pending.values() if p.kind == "open")
        return filled + working

    async def run_cycle(self, submit: bool, tickers: list[str] | None = None) -> CommitteeState:
        self.feeds.fundamentals.reset()
        account, vix, vix3m = await asyncio.gather(self.broker.get_account(), self._index(self.settings.vix_symbol),
                                                   self._index(self.settings.vix3m_symbol))
        watchlist = tickers or self.settings.watchlist
        state = CommitteeState(watchlist=watchlist, vix=vix, vix3m=vix3m, account=account)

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
                result = await self.broker.open(open_position_from_entry(entry, None), entry.order)
            except Exception as exc:  # noqa: BLE001 - record and continue
                result = OrderResult(client_order_id=entry.order.client_order_id, broker=self.broker.name,
                                     broker_order_id=None, status=OrderStatus.REJECTED,
                                     paper=self.broker.paper, message=f"{type(exc).__name__}: {exc}")
            entry.order_result = result
            await self.audit.record_order(plan.run_id, entry.order, result)
            if result.status is OrderStatus.FILLED:
                self._symbols_dirty.set()

    # ---- position monitoring (snapshot path; the stream path is in live()) -----------

    async def monitor_positions(self) -> list[OrderResult]:
        """Sync working orders, mark positions, apply exits, reconcile with the broker."""
        events: list[OrderResult] = []
        for res in await self.broker.sync():
            await self.audit.record_order(None, None, res)
            events.append(res)
            self._symbols_dirty.set()

        positions = self.broker.ledger.open_positions()
        quotes = await self.quotes([leg.occ_symbol for p in positions for leg in p.legs])
        spots: dict[str, float] = {}
        for t in {p.ticker for p in positions}:
            with contextlib.suppress(Exception):
                spots[t] = (await self.feeds.market.get_quote(t)).last
        marks: dict[str, float] = {}
        for pos in positions:
            prices = position_prices(pos, quotes)
            if prices is None:
                log.warning("cannot mark %s %s: missing leg quotes", pos.ticker, pos.position_id)
                continue
            mark, natural = prices
            marks[pos.position_id] = mark
            reason = exit_reason(pos, mark, natural, spots.get(pos.ticker), self.settings.risk.exits)
            if reason:
                events.append(await self._exit(pos, natural, reason))
        if marks:
            await self.broker.update_marks(marks)

        if self.settings.execution.reconcile:
            try:
                issues = await self.broker.reconcile()
            except Exception as exc:  # noqa: BLE001
                issues = [f"reconciliation failed: {exc!r}"]
            for msg in issues:
                log.warning("RECONCILE %s", msg)
            if issues:
                await self.audit.record_event("reconciliation", {"broker": self.broker.name, "issues": issues})
        return events

    async def _exit(self, pos: Position, natural: float, reason: str) -> OrderResult:
        res = await self.broker.close(pos, exit_limit(pos, natural), reason)
        await self.audit.record_order(None, None, res)
        log.info("EXIT %s %s (%s): %s %s", pos.ticker, pos.strategy.value, reason, res.status.value, res.message)
        self._symbols_dirty.set()
        return res

    async def aclose(self) -> None:
        if self._edgar is not None:
            await self._edgar.aclose()

    def stream_symbols(self) -> list[str]:
        live = self.broker.ledger.open_positions()
        return sorted(set(self.settings.watchlist) | self.exits.symbols_for(live))

    async def on_quote(self, q: Quote) -> list[OrderResult]:
        """Tick-level exit evaluation for the positions this quote touches."""
        self.exits.update(q)
        parsed = parse_occ(q.symbol)
        ticker = parsed[0] if parsed else q.symbol
        touched = [p for p in self.broker.ledger.open_positions() if p.ticker == ticker]
        out = []
        for sig in self.exits.evaluate(touched):
            out.append(await self._exit(sig.position, sig.limit_price, sig.reason))
        return out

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
            try:
                await stream_loop()
            except Exception as exc:  # noqa: BLE001 - e.g. sandbox keys cannot open a stream
                log.warning("live price stream unavailable (%s: %s); falling back to snapshot checks every %.0fs",
                            type(exc).__name__, exc, cfg.monitor_every_s)
                print(f"\nNote: live price stream unavailable ({type(exc).__name__}). Continuing with checks every "
                      f"{cfg.monitor_every_s:.0f}s and a full re-evaluation every {cfg.reevaluate_every_s:.0f}s.\n",
                      flush=True)

        async def stream_loop() -> None:
            # Re-subscribe whenever the set of position legs changes.
            while not stop.is_set():
                self._symbols_dirty.clear()
                symbols = self.stream_symbols()
                log.info("streaming %d symbols", len(symbols))
                async for q in self.feeds.market.stream_quotes(symbols):
                    if parse_occ(q.symbol) is None:
                        ref = self.last_spot.get(q.symbol)
                        if ref and abs(q.last / ref - 1) >= cfg.reprice_trigger_pct:
                            log.info("%s moved %.2f%% since last evaluation -> re-run",
                                     q.symbol, (q.last / ref - 1) * 100)
                            self.last_spot[q.symbol] = q.last
                            trigger.set()
                    await self.on_quote(q)
                    if self._symbols_dirty.is_set() or stop.is_set():
                        break

        async def evaluator() -> None:
            while not stop.is_set():
                state = await self.run_cycle(submit)
                print_plan(state)
                trigger.clear()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(trigger.wait(), timeout=cfg.reevaluate_every_s)

        async def monitor() -> None:
            # Snapshot fallback: catches anything the stream missed, syncs fills, reconciles.
            while not stop.is_set():
                await self.monitor_positions()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=cfg.monitor_every_s)

        tasks = [asyncio.create_task(t()) for t in (stream, evaluator, monitor)]
        await stop.wait()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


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
    term = f"{state.vix / state.vix3m:.2f}" if state.vix and state.vix3m else "n/a"
    out.write(f" equity ${a.equity:,.0f}  drawdown {a.daily_drawdown_pct:.2%}  VIX {state.vix}  VIX/VIX3M {term}  "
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
        fl = ts.filings
        if fl:
            flags = fl.red_flags + fl.amber_flags
            out.write(f" {'':<6} {'filings':<12} {fl.meta.status.value:<9} {len(fl.events)} 8-Ks/{fl.lookback_days}d; "
                      f"flags: {', '.join(flags) if flags else 'none'}\n")
        if q and q.vol:
            v = q.vol
            out.write(f" {'':<6} {'quant':<12} {q.meta.status.value:<9} spot {q.spot:.2f} IV {v.atm_iv:.1%} "
                      f"HV {v.hv_30:.1%} fcst {v.forecast_vol:.1%} ({v.forecast_method}) IVR {v.iv_rank:.0f} "
                      f"({v.iv_history_source}); "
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


def _write(path: Path | None, text: str) -> None:
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")
        print(f"wrote {path}", file=sys.stderr)


async def amain_stocks(args: argparse.Namespace, settings: Settings) -> int:
    from equity.committee import EquityCommittee, build_stock_broker
    from equity.report import print_equity_plan, render_equity_html, render_equity_markdown

    feeds = build_feeds(settings)
    audit = AuditStore(settings.storage.sqlite_path)
    committee = EquityCommittee(settings, feeds, build_stock_broker(settings), audit)
    try:
        if args.live:
            await committee.live(submit=not args.no_submit, on_plan=print_equity_plan)
            return 0
        state = await committee.run_cycle(submit=not args.no_submit, tickers=args.tickers)
        if args.html:
            _write(args.html, render_equity_html(state, settings))
        if args.html_fragment:
            _write(args.html_fragment, render_equity_html(state, settings, standalone=False))
        if args.markdown:
            _write(args.markdown, render_equity_markdown(state, settings))
        if args.json:
            assert state.plan is not None
            print(state.plan.model_dump_json(indent=2))
        else:
            print_equity_plan(state)
        return 0
    finally:
        await feeds.aclose()
        await committee.aclose()
        audit.close()


async def amain(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    if getattr(args, "asset_class", None):
        settings.asset_class = args.asset_class
    if settings.asset_class == "stocks":
        return await amain_stocks(args, settings)
    feeds = build_feeds(settings)
    audit = AuditStore(settings.storage.sqlite_path)
    quotes = chain_quote_source(feeds.market)
    broker = build_broker(settings, quotes)
    committee = Committee(settings, feeds, broker, audit, quotes)
    try:
        if args.live:
            await committee.live(submit=not args.no_submit)
            return 0
        await committee.monitor_positions()
        state = await committee.run_cycle(submit=not args.no_submit, tickers=args.tickers)
        if args.html or args.markdown or args.html_fragment:
            from reporting.html_report import render_html, render_markdown

            if args.html:
                Path(args.html).parent.mkdir(parents=True, exist_ok=True)
                Path(args.html).write_text(render_html(state, settings), encoding="utf-8")
                print(f"wrote {args.html}", file=sys.stderr)
            if args.html_fragment:
                Path(args.html_fragment).parent.mkdir(parents=True, exist_ok=True)
                Path(args.html_fragment).write_text(render_html(state, settings, standalone=False), encoding="utf-8")
                print(f"wrote {args.html_fragment}", file=sys.stderr)
            if args.markdown:
                Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
                Path(args.markdown).write_text(render_markdown(state, settings), encoding="utf-8")
        if args.json:
            assert state.plan is not None
            print(state.plan.model_dump_json(indent=2))
        else:
            print_plan(state)
        return 0
    finally:
        await feeds.aclose()
        await broker.aclose()
        await committee.aclose()
        audit.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-agent options trading committee (paper by default)")
    p.add_argument("--config", type=Path, default=Path(__file__).parent / "config" / "config.yaml")
    p.add_argument("--live", action="store_true", help="stream quotes and re-evaluate continuously")
    p.add_argument("--no-submit", action="store_true", help="build the plan but do not send orders")
    p.add_argument("--tickers", nargs="+", type=str.upper, help="override the configured watchlist")
    p.add_argument("--json", action="store_true", help="print the TradePlan as JSON")
    p.add_argument("--html", type=Path, help="also write the run as a self-contained HTML page")
    p.add_argument("--markdown", type=Path, help="also write a Markdown summary of the run")
    p.add_argument("--html-fragment", type=Path,
                   help="also write the page without a document skeleton (for hosts like claude.ai artifacts)")
    p.add_argument("--asset-class", choices=["stocks", "options"],
                   help="override asset_class from the config (default: stocks)")
    p.add_argument("--log-level", default="WARNING")
    return p.parse_args(argv)


if __name__ == "__main__":
    ns = parse_args()
    logging.basicConfig(level=ns.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    raise SystemExit(asyncio.run(amain(ns)))
