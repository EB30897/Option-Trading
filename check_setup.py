"""
Check that your keys and providers work, read-only (never places orders).

    python check_setup.py

Run it after filling in `.env` and switching `providers` in config/config.yaml.
Each line is OK, WARN or FAIL with what to do next. Exit code 1 if anything failed.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import traceback
from collections.abc import Awaitable, Callable
from datetime import date
from pathlib import Path

import httpx

from config.settings import Settings, load_settings

ROOT = Path(__file__).resolve().parent
OK, WARN, FAIL = "OK  ", "WARN", "FAIL"
results: list[tuple[str, str, str]] = []


def report(status: str, name: str, detail: str) -> None:
    results.append((status, name, detail))
    print(f"[{status}] {name}: {detail}", flush=True)


def masked(key: str) -> str:
    v = os.environ.get(key, "")
    return f"set (...{v[-4:]})" if len(v) > 8 else ("set" if v else "missing")


def explain(exc: BaseException, service: str) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code in (401, 403):
            hint = {"Tradier": "key wrong, expired, or for the other environment (a SANDBOX key only works with "
                               "base_url https://sandbox.tradier.com/v1; a brokerage key with https://api.tradier.com/v1)",
                    "Finnhub": "key wrong, or this endpoint needs a paid Finnhub plan"}.get(service, "key rejected")
            return f"HTTP {code}: {hint}"
        if code == 429:
            return "HTTP 429: rate limited, wait a minute and retry"
        return f"HTTP {code} from {service}: {exc.response.text[:200]}"
    if isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout):
        return f"cannot reach {service}: check your internet connection / firewall"
    if isinstance(exc, RuntimeError) and "environment variable" in str(exc):
        return f"{exc} (add it to .env)"
    return f"{type(exc).__name__}: {exc}"


async def check(name: str, service: str, fn: Callable[[], Awaitable[str]]) -> bool:
    try:
        report(OK, name, await fn())
        return True
    except Exception as exc:  # noqa: BLE001 - every failure becomes a readable line
        report(FAIL, name, explain(exc, service))
        if os.environ.get("CHECK_SETUP_DEBUG") == "1":
            traceback.print_exc()
        return False


async def run(settings: Settings) -> None:
    p = settings.providers
    env_file = ROOT / ".env"
    report(OK if env_file.exists() else WARN, ".env file",
           "found" if env_file.exists() else "not found: copy .env.example to .env and fill in your keys")
    report(OK, "providers", f"market_data={p.market_data}, fundamentals={p.fundamentals}, news={p.news}, broker={p.broker}")
    if p.market_data == "synthetic":
        report(WARN, "market data", "SYNTHETIC (simulated prices). Set providers.market_data: tradier for real data")

    # ---- Tradier market data -------------------------------------------------------
    if p.market_data == "tradier":
        report(OK if os.environ.get(p.tradier.api_key_env) else FAIL, p.tradier.api_key_env, masked(p.tradier.api_key_env))
        from data_feeds.tradier import TradierMarketData

        try:
            md = TradierMarketData(p.tradier)
        except Exception as exc:  # noqa: BLE001
            report(FAIL, "Tradier market data", explain(exc, "Tradier"))
        else:
            sandbox = "sandbox" in p.tradier.base_url

            async def quote() -> str:
                q = await md.get_quote("AAPL")
                return f"AAPL last {q.last} ({'sandbox: quotes ~15 min delayed' if sandbox else 'brokerage feed'})"

            async def chain() -> str:
                exps = await md.get_expirations("AAPL")
                if not exps:
                    raise RuntimeError("no expirations returned")
                exp = next((e for e in exps if (e - date.today()).days >= 20), exps[-1])
                ch = await md.get_option_chain("AAPL", exp)
                quoted = sum(1 for c in ch.contracts if c.bid > 0 and c.ask > 0)
                if quoted == 0:
                    raise RuntimeError(f"chain for {exp} has no two-sided quotes (market closed? try during market hours)")
                return f"{len(exps)} expirations; {exp} chain has {len(ch.contracts)} contracts, {quoted} with bid/ask"

            async def history() -> str:
                bars = await md.get_daily_bars("AAPL", 300)
                if len(bars) < 200:
                    raise RuntimeError(f"only {len(bars)} daily bars returned; the vol models need ~300")
                return f"{len(bars)} daily bars, last {bars[-1].day}"

            try:
                await check("Tradier quote", "Tradier", quote)
                await check("Tradier option chain", "Tradier", chain)
                await check("Tradier price history", "Tradier", history)
            finally:
                await md.aclose()
            if sandbox:
                report(WARN, "Tradier streaming", "sandbox keys cannot stream; --live falls back to checking "
                       f"every {settings.live.monitor_every_s:.0f}s (fine for paper trading)")

    # ---- Broker (read-only: account balances) --------------------------------------
    if p.broker != "paper":
        from execution.base import Broker, PositionLedger

        ledger = PositionLedger(ROOT / "data" / "check_setup_ledger.json", 0.0)
        broker: Broker
        try:
            if p.broker == "tradier_sandbox":
                from execution.remote import TradierSandboxBroker

                report(OK if os.environ.get(p.tradier.account_id_env) else FAIL, p.tradier.account_id_env,
                       masked(p.tradier.account_id_env))
                broker = TradierSandboxBroker(p.tradier, ledger)
            else:
                from execution.remote import AlpacaPaperBroker

                broker = AlpacaPaperBroker(p.alpaca, ledger)
        except Exception as exc:  # noqa: BLE001
            report(FAIL, f"broker ({p.broker})", explain(exc, "Tradier" if "tradier" in p.broker else "Alpaca"))
        else:
            async def account() -> str:
                a = await broker.get_account()
                return f"paper account equity ${a.equity:,.2f}, buying power ${a.buying_power:,.2f} (read-only check)"

            async def positions() -> str:
                held = await broker.broker_positions()
                return f"{len(held or {})} option positions at the broker"

            try:
                await check(f"broker ({p.broker}) account", "Tradier" if "tradier" in p.broker else "Alpaca", account)
                await check(f"broker ({p.broker}) positions", "Tradier" if "tradier" in p.broker else "Alpaca", positions)
            finally:
                await broker.aclose()
    else:
        report(OK, "broker", "local paper simulator (no account needed)")

    # ---- Finnhub -------------------------------------------------------------------
    if "finnhub" in (p.fundamentals, p.news):
        from data_feeds.finnhub import FinnhubFundamentals, FinnhubNews

        async def fund() -> str:
            c = FinnhubFundamentals(p.finnhub)
            try:
                f = await c.get_fundamentals("AAPL")
            finally:
                await c.aclose()
            return f"AAPL forward P/E {f.forward_pe}, next earnings {f.next_earnings_date}"

        async def news() -> str:
            from datetime import datetime, timedelta, timezone

            c = FinnhubNews(p.finnhub)
            try:
                items = await c.get_news("AAPL", datetime.now(timezone.utc) - timedelta(days=3))
            finally:
                await c.aclose()
            return f"{len(items)} AAPL headlines in the last 3 days"

        await check("Finnhub fundamentals", "Finnhub", fund)
        await check("Finnhub news", "Finnhub", news)

    # ---- SEC EDGAR + optional keys -------------------------------------------------
    from rag.edgar import EdgarClient, user_agent_has_contact

    ua = os.environ.get("SEC_USER_AGENT", "")
    report(OK if user_agent_has_contact(ua) else WARN, "SEC_USER_AGENT",
           "set with contact email" if user_agent_has_contact(ua) else 'missing contact: add SEC_USER_AGENT="Your Name you@example.com"')

    async def edgar() -> str:
        async with EdgarClient() as e:
            return f"AAPL CIK {await e.cik('AAPL')}"

    if settings.filings.enabled:
        await check("SEC EDGAR", "SEC", edgar)
    report(OK if os.environ.get("ANTHROPIC_API_KEY") else WARN, "ANTHROPIC_API_KEY",
           masked("ANTHROPIC_API_KEY") + ("" if os.environ.get("ANTHROPIC_API_KEY") else
                                          " (optional: filing answers fall back to quotes without it)"))


def main(argv: list[str] | None = None) -> int:
    logging.getLogger("rag.edgar").setLevel(logging.ERROR)  # the checker reports the SEC identity itself
    ap = argparse.ArgumentParser(description="Check keys and data/broker connections (read-only).")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "config.yaml")
    args = ap.parse_args(argv)
    settings = load_settings(args.config)
    print(f"Checking setup with {args.config} (read-only, no orders)\n", flush=True)
    asyncio.run(run(settings))
    fails = [r for r in results if r[0] == FAIL]
    warns = [r for r in results if r[0] == WARN]
    print(f"\n{len(results) - len(fails) - len(warns)} OK, {len(warns)} warnings, {len(fails)} failed")
    if fails:
        print("Fix the FAIL lines above, then run this again. CHECK_SETUP_DEBUG=1 shows full errors.")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
