"""
Backtest / calibration CLI.

    python -m backtest walkforward --tickers AAPL MSFT --days 750 --step 5 --top 3
    python -m backtest replay --scope approved

``walkforward`` uses the configured market-data provider for *daily bars* (synthetic by
default; Tradier serves real history) and the parametric chain model for options.
``replay`` settles past candidates from the audit DB at real expiry closes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from backtest.calibration import calibration_report, format_report
from backtest.historical import HistoricalModelMarket
from backtest.replay import replay_audit
from backtest.walkforward import walk_forward
from config.settings import Settings, load_settings
from core.schemas import Bar
from data_feeds.factory import build_feeds
from storage.audit import AuditStore

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"


async def _history(settings: Settings, tickers: list[str], days: int) -> tuple[dict[str, list[Bar]], dict[str, list[float]] | None]:
    if settings.providers.market_data == "synthetic":
        from data_feeds.synthetic import SyntheticMarket

        syn = SyntheticMarket(seed=settings.providers.synthetic_seed, risk_free_rate=settings.risk_free_rate,
                              history_days=days)
        bars = {t: await syn.get_daily_bars(t, days) for t in tickers}
        iv = {t: list(await syn.get_atm_iv_history(t, days) or []) for t in tickers}
        # The synthetic IV series is one shorter than bars (it starts at the first return)
        iv = {t: ([v[0]] * (len(bars[t]) - len(v)) + v) if v else [] for t, v in iv.items()}
        return bars, {t: v for t, v in iv.items() if v}
    feeds = build_feeds(settings)
    try:
        bars = {t: await feeds.market.get_daily_bars(t, days) for t in tickers}
        return bars, None
    finally:
        await feeds.aclose()


async def _walkforward(args: argparse.Namespace, settings: Settings) -> int:
    tickers = args.tickers or settings.watchlist
    bars, iv = await _history(settings, tickers, args.days)
    market = HistoricalModelMarket(bars, iv, settings.risk_free_rate, vrp=args.vrp,
                                   seed=settings.providers.synthetic_seed)
    print(f"walk-forward: {len(tickers)} tickers, {len(bars[tickers[0]])} sessions, step {args.step}, "
          f"top {args.top}/ticker, IV source {market.iv_source}, provider {settings.providers.market_data}",
          file=sys.stderr)
    outcomes = await walk_forward(settings, market, tickers, step_days=args.step, warmup_days=args.warmup,
                                  top_n=args.top, progress=lambda m: print("  " + m, file=sys.stderr))
    return _report(outcomes, args)


async def _replay(args: argparse.Namespace, settings: Settings) -> int:
    audit = AuditStore(settings.storage.sqlite_path)
    feeds = build_feeds(settings)
    try:
        outcomes = await replay_audit(audit, feeds.market, scope=args.scope)
    finally:
        await feeds.aclose()
        audit.close()
    return _report(outcomes, args)


def _report(outcomes: list, args: argparse.Namespace) -> int:  # type: ignore[type-arg]
    if not outcomes:
        print("no settled outcomes yet (expiries must have passed)")
        return 1
    rep = calibration_report(outcomes)
    print(format_report(rep))
    if args.json:
        Path(args.json).write_text(json.dumps({"report": rep.model_dump(mode="json"),
                                               "outcomes": [o.model_dump(mode="json") for o in outcomes]}, indent=2))
        print(f"wrote {args.json}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m backtest")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--json", help="write report + outcomes to this JSON file")
    sub = p.add_subparsers(dest="cmd", required=True)
    wf = sub.add_parser("walkforward", help="point-in-time simulation of the Quant agent")
    wf.add_argument("--tickers", nargs="+", type=str.upper)
    wf.add_argument("--days", type=int, default=750, help="sessions of daily history to load")
    wf.add_argument("--step", type=int, default=5, help="sessions between decision dates")
    wf.add_argument("--warmup", type=int, default=150, help="sessions before the first decision")
    wf.add_argument("--top", type=int, default=3, help="candidates per ticker per decision date")
    wf.add_argument("--vrp", type=float, default=1.1, help="IV = HV20 x vrp when no IV history exists")
    rp = sub.add_parser("replay", help="settle past candidates from the audit DB")
    rp.add_argument("--scope", choices=["all", "approved", "executed"], default="approved")
    args = p.parse_args(argv)
    settings = load_settings(args.config)
    runner = _walkforward if args.cmd == "walkforward" else _replay
    return asyncio.run(runner(args, settings))


if __name__ == "__main__":
    raise SystemExit(main())
