"""
End-to-end smoke tests: run every CLI exactly as a user would, in a throwaway project
directory, offline. These catch wiring breaks (imports, argument parsing, config paths,
report rendering) that unit tests on individual modules miss.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "data" / "rag"


@pytest.fixture(scope="module")
def workdir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A config copy whose relative data paths (data/*.db, ledgers) land in a temp dir."""
    d = tmp_path_factory.mktemp("proj")
    (d / "config").mkdir()
    shutil.copy(ROOT / "config" / "config.yaml", d / "config" / "config.yaml")
    return d


def run(args: list[str], workdir: Path, ok_codes: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "OPTIONS_COMMITTEE_OFFLINE": "1", "PYTHONPATH": str(ROOT)}
    env.pop("ANTHROPIC_API_KEY", None)  # never spend money from tests
    proc = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode in ok_codes, f"{args} exited {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "Traceback" not in proc.stderr, proc.stderr
    return proc


def cfg(workdir: Path) -> list[str]:
    return ["--config", str(workdir / "config" / "config.yaml")]


def test_main_plan_json(workdir: Path) -> None:
    out = run(["main.py", *cfg(workdir), "--asset-class", "options", "--no-submit", "--json", "--tickers", "AAPL",
               "MSFT"], workdir).stdout
    plan = json.loads(out)
    assert plan["mode"] == "paper" and plan["watchlist"] == ["AAPL", "MSFT"]
    assert (workdir / "data" / "audit.db").exists()


def test_main_html_and_markdown_reports(workdir: Path) -> None:
    html, md = workdir / "site" / "index.html", workdir / "site" / "summary.md"
    run(["main.py", *cfg(workdir), "--asset-class", "options", "--no-submit", "--tickers", "AAPL", "--html", str(html),
         "--markdown", str(md)], workdir)
    assert html.read_text(encoding="utf-8").startswith("<!doctype html>")
    assert md.read_text(encoding="utf-8").startswith("## Daily trade plan")


def test_main_paper_cycle_and_console_report(workdir: Path) -> None:
    out = run(["main.py", *cfg(workdir), "--asset-class", "options", "--tickers", "JPM", "NVDA"], workdir).stdout
    assert "DAILY TRADE PLAN" in out and "mode=PAPER" in out


def test_stock_mode_is_default_and_writes_reports(workdir: Path) -> None:
    html, md = workdir / "site" / "stocks.html", workdir / "site" / "stocks.md"
    out = run(["main.py", *cfg(workdir), "--no-submit", "--tickers", "AAPL", "MSFT", "JPM", "--html", str(html),
               "--markdown", str(md)], workdir).stdout
    assert "STOCK PLAN" in out and "long-only, cash account" in out
    assert "Daily stock plan" in html.read_text(encoding="utf-8")
    assert md.read_text(encoding="utf-8").startswith("## Daily stock plan")
    plan = json.loads(run(["main.py", *cfg(workdir), "--no-submit", "--json", "--tickers", "AAPL"], workdir).stdout)
    assert plan["watchlist"] == ["AAPL"] and all(e["order"] is None or e["order"]["side"] == "buy"
                                                 for e in plan["entries"])


def test_stock_paper_cycle_keeps_cash_non_negative(workdir: Path) -> None:
    run(["main.py", *cfg(workdir), "--tickers", "AAPL", "MSFT", "JPM", "NVDA"], workdir)
    ledger = json.loads((workdir / "data" / "stock_ledger.json").read_text(encoding="utf-8"))
    assert ledger["cash"] >= 0


def test_stock_backtest_cli(workdir: Path) -> None:
    proc = run(["-m", "equity.backtest", *cfg(workdir), "--tickers", "AAPL", "MSFT", "--days", "600"], workdir)
    assert "buy & hold" in (proc.stdout + proc.stderr).lower()


def test_backtest_walkforward(workdir: Path) -> None:
    proc = run(["-m", "backtest", *cfg(workdir), "walkforward", "--tickers", "AAPL", "--days", "320", "--step", "20",
                "--top", "1"], workdir)
    assert "walk-forward:" in proc.stderr and "CALIBRATION" in proc.stdout


def test_backtest_replay_with_nothing_expired(workdir: Path) -> None:
    proc = run(["-m", "backtest", *cfg(workdir), "replay"], workdir, ok_codes=(0, 1))
    assert "no settled outcomes" in proc.stdout or "CALIBRATION" in proc.stdout


def test_research_collect_report_status(workdir: Path) -> None:
    db = str(workdir / "research_test.db")
    run(["-m", "research", *cfg(workdir), "--db", db, "collect", "--market", "--tickers", "AAPL"], workdir)
    run(["-m", "research", *cfg(workdir), "--db", db, "report", "--out", str(workdir / "F.md")], workdir)
    md = (workdir / "F.md").read_text()
    assert "# Research findings" in md and "insufficient data" in md  # no FRED data offline: degrade, don't crash
    status = json.loads(run(["-m", "research", *cfg(workdir), "--db", db, "status"], workdir).stdout)
    assert status["rows"]["surface"] > 0


def test_rag_ingest_ask_eval_stats(workdir: Path) -> None:
    run(["-m", "rag", *cfg(workdir), "ingest-file", str(FIXTURES / "acme_10k.htm"), "--ticker", "ACME", "--form", "10-K"],
        workdir)
    run(["-m", "rag", *cfg(workdir), "ingest-file", str(FIXTURES / "globex_8k.htm"), "--ticker", "GLBX", "--form", "8-K"],
        workdir)
    ans = run(["-m", "rag", *cfg(workdir), "ask", "Why must Globex restate its financials?", "--ticker", "GLBX",
               "--no-llm", "--show-chunks"], workdir)
    assert "[1]" in ans.stdout and "CITATION CHECK FAILED" not in ans.stderr
    res = json.loads(run(["-m", "rag", *cfg(workdir), "eval", "--cases", str(FIXTURES / "eval.json"), "--k", "3"],
                         workdir).stdout)
    assert res["hybrid"]["recall@3"] >= 0.8
    stats = json.loads(run(["-m", "rag", *cfg(workdir), "stats"], workdir).stdout)
    assert stats["chunks"] > 0
