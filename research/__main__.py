"""
Research CLI.

    python -m research collect --public            # FRED: VIX, VIX3M, S&P 500, T-bills
    python -m research collect --market            # today's surface/bars/headlines per ticker
    python -m research collect --edgar             # recent 8-K item codes per ticker (SEC EDGAR)
    python -m research report --out research/FINDINGS.md [--json findings.json]
    python -m research status
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from config.settings import load_settings
from research import studies
from research.db import ResearchDB
from research.report import render

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "research.db"


async def _collect(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    db_path = args.db
    if args.market and settings.providers.market_data == "synthetic" and db_path == DEFAULT_DB:
        # Never mix synthetic option data into the real research dataset.
        db_path = DEFAULT_DB.with_name("research_synthetic.db")
        print(f"market provider is synthetic: writing to {db_path}", file=sys.stderr)
    db = ResearchDB(db_path)
    tickers = args.tickers or settings.watchlist
    if args.public:
        from research.public_data import collect_fred

        print("FRED:", collect_fred(db))
    if args.market:
        from data_feeds.factory import build_feeds
        from research.collect import collect_market

        feeds = build_feeds(settings)
        try:
            print("market:", await collect_market(db, feeds, settings, tickers))
        finally:
            await feeds.aclose()
    if args.edgar:
        from rag.edgar import EdgarClient, collect_8k_events

        async with EdgarClient() as edgar:
            print("edgar:", await collect_8k_events(db, edgar, tickers))
    db.close()
    return 0


def _report(args: argparse.Namespace) -> int:
    db = ResearchDB(args.db)
    results: dict[str, dict[str, Any]] = {}
    for fn in (*studies.INDEX_STUDIES, *studies.COLLECTED_STUDIES):
        try:
            results[fn.__name__] = fn(db)
        except LookupError as exc:
            results[fn.__name__] = {"study": fn.__name__, "status": "insufficient_data", "detail": str(exc)}
    md = render(results, db.counts())
    if args.out:
        Path(args.out).write_text(md)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(md)
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2, default=str))
    db.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m research")
    p.add_argument("--config", type=Path, default=ROOT / "config" / "config.yaml")
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--public", action="store_true")
    c.add_argument("--market", action="store_true")
    c.add_argument("--edgar", action="store_true")
    c.add_argument("--tickers", nargs="+", type=str.upper)
    r = sub.add_parser("report")
    r.add_argument("--out")
    r.add_argument("--json")
    sub.add_parser("status")
    args = p.parse_args(argv)
    if args.cmd == "collect":
        return asyncio.run(_collect(args))
    if args.cmd == "report":
        return _report(args)
    db = ResearchDB(args.db)
    print(json.dumps({"rows": db.counts(), "surface_days": len(db.collected_days())}, indent=2))
    db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
