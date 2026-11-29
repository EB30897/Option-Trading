"""Stock-mode reports: console, self-contained HTML (or fragment), and Markdown."""

from __future__ import annotations

import sys

from config.settings import Settings
from core.equity_schemas import EquityPlanEntry, EquityState, EquityTickerState
from reporting.html_report import _CSS, TITLE, _e, _kpi, _li, _pct


def _usd(x: float) -> str:
    return f"${x:,.2f}" if abs(x) < 1000 else f"${x:,.0f}"


def print_equity_plan(state: EquityState) -> None:
    plan = state.plan
    assert plan is not None
    a = state.account
    w = sys.stdout.write
    w("\n" + "=" * 92 + "\n")
    w(f" STOCK PLAN  run {plan.run_id[:8]}  {plan.as_of:%Y-%m-%d %H:%M UTC}  mode={plan.mode.upper()}  long-only, cash account\n")
    w(f" equity {_usd(a.equity)}  cash {_usd(a.cash)}  open positions {len(a.positions)}  VIX {state.vix}  "
      f"buy setups {plan.candidates_considered}\n")
    w("=" * 92 + "\n")
    for ex in state.exits:
        w(f" EXIT {ex.message}\n")
    for ts in state.tickers.values():
        e = ts.equity
        if e and e.candidate:
            s = e.candidate.signals
            w(f" {ts.ticker:<6} setup   trend {e.candidate.trend_score:+.2f}  12-1 mom {s.momentum_12_1:+.1%}  "
              f"vol {s.vol_20d:.0%}  composite {ts.scored.composite if ts.scored else 0:+.3f}\n")
        else:
            w(f" {ts.ticker:<6} no buy  {e.reason if e else '-'}\n")
    w("-" * 92 + "\n")
    if not plan.entries:
        w(f" NO NEW BUYS: {plan.no_trade_reason}\n")
    for en in plan.entries:
        c, r = en.scored.candidate, en.risk
        w(f" #{en.rank} BUY {r.shares} {c.ticker} (~{_usd(r.position_value)})  composite {en.scored.composite:+.3f}\n")
        for line in c.justification:
            w(f"    - {line}\n")
        w(f"    - risk: {_usd(r.capital_at_risk)} to the stop ({r.risk_pct_of_equity:.2%} of equity)\n")
        for note in en.scored.conflicts:
            w(f"    ! {note}\n")
        if en.order:
            w(f"    > ORDER buy {en.order.shares} {en.order.ticker} limit {en.order.limit_price:.2f} (day)\n")
        if en.order_result:
            w(f"    > {en.order_result.status.value}: {en.order_result.message}\n")
    if a.positions:
        w("-" * 92 + "\n OPEN POSITIONS\n")
        for p in a.positions:
            w(f"   {p.ticker:<6} {p.shares} @ {p.entry_price:.2f}  stop {p.stop:.2f}  "
              f"target {p.target if p.target else '-'}  opened {p.opened_at:%Y-%m-%d}\n")
    if plan.vetoed:
        w("-" * 92 + "\n VETOED:\n")
        for d in plan.vetoed[:8]:
            w(f"   {d.ticker}: {', '.join(d.veto_reasons)}\n")
    w("=" * 92 + "\n")


def _entry(e: EquityPlanEntry) -> str:
    c, r = e.scored.candidate, e.risk
    res = e.order_result
    status = (f'<span class="chip">{_e(res.status.value)}: {_e(res.message)}</span>' if res
              else '<span class="chip">plan only (not submitted)</span>')
    factors = " ".join(f'<span class="chip">{_e(k)} {v:+.2f}</span>' for k, v in e.scored.factor_scores.items())
    return f"""
<div class="card">
  <div class="head"><h3>#{e.rank} Buy {r.shares} {_e(c.ticker)}</h3>
  <div>{status}<span class="chip">composite {e.scored.composite:+.3f}</span></div></div>
  <div class="grid">
    <div><span>Entry (approx.)</span><b>{c.entry:.2f}</b></div>
    <div><span>Position value</span><b>{_usd(r.position_value)}</b></div>
    <div><span>Stop-loss</span><b>{c.stop:.2f} ({(c.stop / c.entry - 1):+.1%})</b></div>
    <div><span>Target</span><b>{f"{c.target:.2f} ({(c.target / c.entry - 1):+.1%})" if c.target else "trailing stop"}</b></div>
    <div><span>Risk to stop</span><b>{_usd(r.capital_at_risk)} ({_pct(r.risk_pct_of_equity, 2)})</b></div>
    <div><span>12-1 month momentum</span><b>{_pct(c.signals.momentum_12_1)}</b></div>
  </div>
  <p class="sub">Factors</p><div>{factors}</div>
  {_li(e.scored.conflicts, "warn")}
  <details><summary class="sub">Why this setup</summary>{_li(c.justification)}</details>
</div>"""


def _row(ts: EquityTickerState) -> str:
    f, s, e, fl = ts.fundamental, ts.sentiment, ts.equity, ts.filings
    fund = f"{f.health_score:.0f} {f.fair_value_bias.value}" if f else "-"
    news = f"{s.effective_signal:+.2f}" + (" stale" if s.stale else "") if s else "-"
    if e and e.candidate:
        sg = e.candidate.signals
        setup = f"buy setup: trend {e.candidate.trend_score:+.2f}, mom {_pct(sg.momentum_12_1)}, vol {_pct(sg.vol_20d, 0)}"
    else:
        setup = f"no buy: {e.reason if e else '-'}"
    flags = (fl.red_flags + fl.amber_flags) if fl else []
    cls = "bad" if fl and fl.red_flags else "warn" if flags else ""
    return (f"<tr><td><b>{_e(ts.ticker)}</b></td><td>{_e(fund)}</td>"
            f"<td class='num'>{_e(f.next_earnings_date) if f and f.next_earnings_date else '-'}</td><td>{_e(news)}</td>"
            f"<td>{_e(setup)}</td><td class='{cls}'>{_e('; '.join(flags) or 'none') if fl else '-'}</td></tr>")


def render_equity_html(state: EquityState, settings: Settings, standalone: bool = True) -> str:
    plan = state.plan
    if plan is None:
        raise ValueError("state has no plan")
    a = state.account
    synthetic = settings.providers.market_data == "synthetic"
    banner = ('<div class="banner">Market data is <b>SYNTHETIC</b> (simulated prices). These buys show how the system '
              "reasons; they are not trade ideas.</div>" if synthetic else "")
    entries = "".join(_entry(e) for e in plan.entries) or (
        f'<div class="card"><b>No new buys today.</b> <span class="sub">{_e(plan.no_trade_reason or "")}</span></div>')
    exits = _li([x.message for x in state.exits])
    pos_rows = "".join(
        f"<tr><td><b>{_e(p.ticker)}</b></td><td class='num'>{p.shares}</td><td class='num'>{p.entry_price:.2f}</td>"
        f"<td class='num'>{p.stop:.2f}</td><td class='num'>{f'{p.target:.2f}' if p.target else '-'}</td>"
        f"<td class='num'>{p.opened_at:%Y-%m-%d}</td></tr>" for p in a.positions)
    positions = (f'<div class="card scroll"><table><tr><th>Stock</th><th>Shares</th><th>Entry</th><th>Stop</th>'
                 f"<th>Target</th><th>Opened</th></tr>{pos_rows}</table></div>") if pos_rows else \
        '<div class="card sub">No open positions.</div>'
    vetoed = "".join(f"<tr><td>{_e(d.ticker)}</td><td class='bad'>{_e(', '.join(d.veto_reasons))}</td></tr>"
                     for d in plan.vetoed[:20])
    body = f"""<main>
<h1>Daily stock plan</h1>
<div class="sub">{plan.as_of:%A %d %B %Y, %H:%M UTC} &middot; run <code>{_e(plan.run_id[:8])}</code> &middot;
{_e(plan.mode.upper())} &middot; long-only cash account &middot; data: {_e(settings.providers.market_data)}</div>
{banner}
<div class="kpis">
{_kpi("Account equity", _usd(a.equity))}
{_kpi("Cash", _usd(a.cash))}
{_kpi("Open positions", str(len(a.positions)))}
{_kpi("VIX", f"{state.vix:.2f}" if state.vix else "n/a")}
{_kpi("Buy setups", str(plan.candidates_considered))}
{_kpi("New buys", str(len(plan.entries)), "good" if plan.entries else "")}
</div>
<h2>New buys</h2>{entries}
{f'<h2>Exits this run</h2><div class="card">{exits}</div>' if exits else ''}
<h2>Open positions</h2>{positions}
<h2>What each agent saw</h2>
<div class="card scroll"><table><tr><th>Stock</th><th>Fundamentals</th><th>Earnings</th><th>News</th><th>Price setup</th>
<th>8-K flags</th></tr>{"".join(_row(ts) for ts in state.tickers.values())}</table></div>
{f'<h2>Vetoed ({len(plan.vetoed)})</h2><div class="card scroll"><table><tr><th>Stock</th><th>Reasons</th></tr>{vetoed}</table></div>' if vetoed else ''}
<h2>Committee notes</h2><div class="card">{_li(plan.rationale)}</div>
<footer>Generated by the Options Committee in stock mode (paper trading, long-only, no margin). Not investment advice.</footer>
</main>"""
    if not standalone:
        return f'<title>{TITLE}</title>\n<meta name="claude:viewport-fit-sides" content="cover">\n<style>{_CSS}</style>\n{body}\n'
    return (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
            f"<title>{TITLE}</title><style>{_CSS}</style></head>\n<body>{body}</body></html>\n")


def render_equity_markdown(state: EquityState, settings: Settings) -> str:
    plan = state.plan
    if plan is None:
        raise ValueError("state has no plan")
    a = state.account
    lines = [f"## Daily stock plan: {plan.as_of:%Y-%m-%d %H:%M UTC}", ""]
    if settings.providers.market_data == "synthetic":
        lines += ["> **Synthetic market data**: demonstration only, not trade ideas.", ""]
    lines += [f"Equity **{_usd(a.equity)}** · cash **{_usd(a.cash)}** · {len(a.positions)} open positions · "
              f"VIX **{state.vix}**", ""]
    if plan.entries:
        lines += ["| # | Buy | Shares | Entry | Stop | Target | Risk | Composite |", "|---|---|---|---|---|---|---|---|"]
        for e in plan.entries:
            c, r = e.scored.candidate, e.risk
            lines.append(f"| {e.rank} | {c.ticker} | {r.shares} | {c.entry:.2f} | {c.stop:.2f} | "
                         f"{f'{c.target:.2f}' if c.target else 'trail'} | {_usd(r.capital_at_risk)} | {e.scored.composite:+.3f} |")
    else:
        lines.append(f"**No new buys:** {plan.no_trade_reason}")
    if state.exits:
        lines += ["", "**Exits:** " + "; ".join(x.message for x in state.exits)]
    return "\n".join(lines) + "\n"
