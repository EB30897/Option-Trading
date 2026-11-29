"""
Render one committee run as a self-contained HTML page (and a Markdown summary).

The page has no external resources (no scripts, fonts or CDNs), so it can be opened
from disk, attached to a CI run, or hosted anywhere. Every piece of text that came
from outside (headlines, filing descriptions, broker messages) is HTML-escaped.
"""

from __future__ import annotations

import html
import math
from collections.abc import Iterable

from config.settings import Settings
from core.schemas import CommitteeState, PlanEntry, TickerState

_DARK = ("--bg:#131517;--card:#1c1f22;--ink:#e8eaec;--muted:#9aa1a8;--line:#2e3338;--accent:#7fb0e0;"
         "--good:#5cc18f;--warn:#e0a446;--bad:#f07a70;--chip:#262a2e;color-scheme:dark")
_CSS = """
/* Dense trading-desk report: summary tiles first, then trades, then per-agent detail. */
:root{--bg:#f5f6f7;--card:#fff;--ink:#1b1e21;--muted:#636b73;--line:#e1e4e7;--accent:#2f5d8a;
--good:#1f7a4d;--warn:#9a5d00;--bad:#b3261e;--chip:#eceef0}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){""" + _DARK + """}}
:root[data-theme="dark"]{""" + _DARK + """}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1080px;margin:0 auto;padding-block:24px 48px;
padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
h1,h2,h3{text-wrap:balance}.kpi,.card,.grid div{min-width:0}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 10px}h3{font-size:16px;margin:0}
.sub{color:var(--muted);font-size:13px}
.banner{border:1px solid var(--warn);color:var(--warn);background:var(--card);border-radius:8px;padding:10px 12px;
margin:14px 0;font-size:14px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:14px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.kpi b{display:block;font-size:19px;font-variant-numeric:tabular-nums}.kpi span{color:var(--muted);font-size:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:14px}
.head{display:flex;flex-wrap:wrap;gap:8px;align-items:baseline;justify-content:space-between}
.chip{display:inline-block;background:var(--chip);border-radius:999px;padding:1px 9px;font-size:12px;margin:2px 4px 2px 0}
.good{color:var(--good)}.warn{color:var(--warn)}.bad{color:var(--bad)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:6px 16px;margin:10px 0}
.grid div span{display:block;color:var(--muted);font-size:12px}
.grid div b{font-variant-numeric:tabular-nums;font-weight:600}
ul{margin:6px 0;padding-left:18px}li{margin:2px 0}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600;white-space:nowrap}td.num{font-variant-numeric:tabular-nums;white-space:nowrap}
code{font-size:12px}footer{color:var(--muted);font-size:12px;margin-top:32px}
"""


def _e(x: object) -> str:
    return html.escape(str(x), quote=True)


def _usd(x: float) -> str:
    return "unlimited" if not math.isfinite(x) else f"${x:,.0f}"


def _pct(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}%}"


def _kpi(label: str, value: str, cls: str = "") -> str:
    return f'<div class="kpi"><b class="{cls}">{_e(value)}</b><span>{_e(label)}</span></div>'


def _li(items: Iterable[str], cls: str = "") -> str:
    rows = "".join(f'<li class="{cls}">{_e(i)}</li>' for i in items)
    return f"<ul>{rows}</ul>" if rows else ""


def _entry(e: PlanEntry) -> str:
    c, r = e.scored.candidate, e.risk
    res = e.order_result
    status = (f'<span class="chip">{_e(res.broker)}: {_e(res.status.value)}</span>' if res
              else '<span class="chip">plan only (not submitted)</span>')
    legs = "".join(
        f"<tr><td>{_e(leg.side)}</td><td>{_e(leg.kind.value)}</td><td class='num'>{leg.strike:g}</td>"
        f"<td class='num'>{leg.ratio * r.contracts}</td><td class='num'>{leg.bid:.2f} / {leg.ask:.2f}</td>"
        f"<td class='num'>{_pct(leg.iv)}</td><td><code>{_e(leg.occ_symbol)}</code></td></tr>"
        for leg in c.legs)
    order = ""
    if e.order:
        order = (f"<p class='sub'>Order: {_e(e.order.price_effect)} limit {e.order.limit_price:.2f}, "
                 f"{_e(e.order.time_in_force)}</p>")
    notes = _li(e.scored.conflicts, "warn") + _li(e.scored.adjustments)
    factors = " ".join(f'<span class="chip">{_e(k)} {v:+.2f}</span>' for k, v in e.scored.factor_scores.items())
    return f"""
<div class="card">
  <div class="head"><h3>#{e.rank} {_e(c.ticker)} &middot; {_e(c.strategy.value.replace('_', ' '))}</h3>
  <div>{status}<span class="chip">exp {_e(c.expiration)} ({c.dte} DTE)</span>
  <span class="chip">composite {e.scored.composite:+.3f}</span></div></div>
  <div class="grid">
    <div><span>Contracts</span><b>{r.contracts}</b></div>
    <div><span>Capital at risk</span><b>{_usd(r.capital_at_risk)} ({_pct(r.risk_pct_of_equity, 2)})</b></div>
    <div><span>Max profit</span><b>{_usd(c.risk.max_profit * r.contracts)}</b></div>
    <div><span>Expected value</span><b>{_usd(c.risk.expected_value * r.contracts)}</b></div>
    <div><span>PoP (forecast / market)</span><b>{_pct(c.risk.pop_forecast)} / {_pct(c.risk.pop_risk_neutral)}</b></div>
    <div><span>Breakeven</span><b>{_e(', '.join(f'{b:.2f}' for b in c.risk.breakevens))}</b></div>
    <div><span>Stop</span><b>{_e(r.stop_loss.description if r.stop_loss else '-')}</b></div>
    <div><span>Target</span><b>{_e(r.take_profit.description if r.take_profit else '-')}</b></div>
  </div>
  <div class="scroll"><table><tr><th>Side</th><th>Type</th><th>Strike</th><th>Qty</th><th>Bid / Ask</th><th>IV</th>
  <th>Contract</th></tr>{legs}</table></div>
  {order}
  <p class="sub" style="margin-top:10px">Factors</p><div>{factors}</div>
  {notes}
  <details><summary class="sub">Quant justification</summary>{_li(c.justification)}</details>
</div>"""


def _ticker_row(ts: TickerState) -> str:
    f, s, q, fl = ts.fundamental, ts.sentiment, ts.quant, ts.filings
    fund = f"{f.health_score:.0f} {f.fair_value_bias.value}, bias {f.directional_bias:+.2f}" if f else "-"
    earn = _e(f.next_earnings_date) if f and f.next_earnings_date else "-"
    if s:
        tags = (" stale" if s.stale else "") + (" macro" if s.macro_risk_flag else "")
        sent = f"{s.effective_signal:+.2f} {s.dominant_catalyst.value if s.dominant_catalyst else ''}{tags}"
    else:
        sent = "-"
    if q and q.vol:
        v = q.vol
        quant = f"IV {_pct(v.atm_iv)} / HV {_pct(v.hv_30)} / fcst {_pct(v.forecast_vol)}, IVR {v.iv_rank:.0f}"
    else:
        quant = q.meta.error or "no candidates" if q else "-"
    flags = (fl.red_flags + fl.amber_flags) if fl else []
    cls = "bad" if fl and fl.red_flags else "warn" if flags else ""
    filing = f'<span class="{cls}">{_e("; ".join(flags) or "none")}</span>' if fl else "-"
    return (f"<tr><td><b>{_e(ts.ticker)}</b></td><td>{_e(fund)}</td><td class='num'>{earn}</td>"
            f"<td>{_e(sent)}</td><td class='num'>{_e(quant)}</td><td>{filing}</td></tr>")


TITLE = "Options Committee Daily Plan"


def render_html(state: CommitteeState, settings: Settings, standalone: bool = True) -> str:
    """
    ``standalone=True``: a complete HTML document (open from disk, CI artifact).
    ``standalone=False``: the page content only, for hosts that wrap pages in their own
    document skeleton (e.g. a claude.ai artifact). The title stays the same every day.
    """
    plan = state.plan
    if plan is None:
        raise ValueError("state has no plan")
    a = state.account
    synthetic = settings.providers.market_data == "synthetic"
    term = state.vix / state.vix3m if state.vix and state.vix3m else None
    regime = ("n/a" if term is None else f"{term:.2f} " + ("backwardation" if term > settings.risk.regime.backwardation_threshold
                                                          else "contango"))
    banner = ('<div class="banner">Market data is <b>SYNTHETIC</b> (simulated prices). These trades demonstrate the '
              "system's reasoning; they are not trade ideas. Set <code>providers.market_data</code> to a real feed.</div>"
              if synthetic else "")
    entries = "".join(_entry(e) for e in plan.entries) or (
        f'<div class="card"><b>No trade today.</b> <span class="sub">{_e(plan.no_trade_reason or "")}</span></div>')
    vetoed = "".join(f"<tr><td>{_e(d.ticker)}</td><td><code>{_e(d.candidate_id)}</code></td>"
                     f"<td class='bad'>{_e(', '.join(d.veto_reasons))}</td></tr>" for d in plan.vetoed[:20])
    vetoed_html = (f'<h2>Vetoed by the Risk Manager ({len(plan.vetoed)})</h2><div class="card scroll"><table>'
                   f"<tr><th>Ticker</th><th>Candidate</th><th>Reasons</th></tr>{vetoed}</table></div>") if vetoed else ""
    rows = "".join(_ticker_row(ts) for ts in state.tickers.values())
    body = f"""<main>
<h1>Daily trade plan</h1>
<div class="sub">{plan.as_of:%A %d %B %Y, %H:%M UTC} &middot; run <code>{_e(plan.run_id[:8])}</code> &middot;
mode {_e(plan.mode.upper())} &middot; data: {_e(settings.providers.market_data)}</div>
{banner}
<div class="kpis">
{_kpi("Account equity", f"${a.equity:,.0f}")}
{_kpi("Daily drawdown", _pct(a.daily_drawdown_pct, 2), "bad" if a.daily_drawdown_pct > 0.02 else "")}
{_kpi("VIX", f"{state.vix:.2f}" if state.vix else "n/a")}
{_kpi("VIX / VIX3M", regime, "warn" if term and term > settings.risk.regime.backwardation_threshold else "")}
{_kpi("Candidates scored", str(plan.candidates_considered))}
{_kpi("Trades", str(len(plan.entries)), "good" if plan.entries else "")}
</div>
<h2>Trades</h2>{entries}
<h2>What each agent saw</h2>
<div class="card scroll"><table>
<tr><th>Ticker</th><th>Fundamentals</th><th>Earnings</th><th>News signal</th><th>Volatility</th><th>8-K flags</th></tr>
{rows}</table></div>
{vetoed_html}
<h2>Committee notes</h2><div class="card">{_li(plan.rationale)}</div>
<footer>Generated by the Options Committee (paper trading). Not investment advice.
Model outputs are only as good as their inputs; see research/FINDINGS.md for what has and has not been validated.</footer>
</main>"""
    if not standalone:
        return (f'<title>{TITLE}</title>\n<meta name="claude:viewport-fit-sides" content="cover">\n'
                f"<style>{_CSS}</style>\n{body}\n")
    return (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
            f"<title>{TITLE}</title><style>{_CSS}</style></head>\n<body>{body}</body></html>\n")


def render_markdown(state: CommitteeState, settings: Settings) -> str:
    """Compact Markdown summary (GitHub Actions job summary, chat, etc.)."""
    plan = state.plan
    if plan is None:
        raise ValueError("state has no plan")
    lines = [f"## Daily trade plan: {plan.as_of:%Y-%m-%d %H:%M UTC}", ""]
    if settings.providers.market_data == "synthetic":
        lines += ["> **Synthetic market data**: demonstration only, not trade ideas.", ""]
    term = f"{state.vix / state.vix3m:.2f}" if state.vix and state.vix3m else "n/a"
    lines += [f"VIX **{state.vix}** · VIX/VIX3M **{term}** · equity **${state.account.equity:,.0f}** · "
              f"{plan.candidates_considered} candidates scored", ""]
    if not plan.entries:
        lines += [f"**No trade:** {plan.no_trade_reason}", ""]
    else:
        lines += ["| # | Ticker | Strategy | Expiry | Contracts | Capital at risk | EV | PoP | Composite |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for e in plan.entries:
            c, r = e.scored.candidate, e.risk
            lines.append(f"| {e.rank} | {c.ticker} | {c.strategy.value.replace('_', ' ')} | {c.expiration} | "
                         f"{r.contracts} | {_usd(r.capital_at_risk)} | {_usd(c.risk.expected_value * r.contracts)} | "
                         f"{_pct(c.risk.pop_forecast)} | {e.scored.composite:+.3f} |")
        lines.append("")
    flags = [f"{ts.ticker}: {', '.join(ts.filings.red_flags + ts.filings.amber_flags)}"
             for ts in state.tickers.values() if ts.filings and (ts.filings.red_flags or ts.filings.amber_flags)]
    if flags:
        lines += ["**8-K flags:** " + "; ".join(flags), ""]
    if plan.vetoed:
        lines += [f"**Vetoed:** {len(plan.vetoed)} candidates "
                  f"({', '.join(sorted({r for d in plan.vetoed for r in d.veto_reasons}))})", ""]
    return "\n".join(lines)
