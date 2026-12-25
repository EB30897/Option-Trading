"""HTML pages for the simulator and the paper record. Self-contained: no external scripts or fonts."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import date

import numpy as np

from config.settings import Settings
from equity.engine import Costs
from equity.paper_record import Record, pass_mark
from equity.simulator import SimResult, chance, skill_rank, verdict
from reporting.html_report import _CSS, _e, _kpi, _li

_DARK = "--s1:#338ced;--s2:#e76624;--s3:#9aa1a8"
_CHART_CSS = """
:root{--s1:#257de0;--s2:#f47230;--s3:#7a828a}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){""" + _DARK + """}}
:root[data-theme="dark"]{""" + _DARK + """}
.verdict{font-size:17px;line-height:1.45;margin:0 0 10px;max-width:70ch}
.chart{position:relative;margin:6px 0 10px}.chart svg{display:block;width:100%;height:auto;touch-action:pan-y}
.chart text{fill:var(--muted);font-size:12px}.chart .gridline{stroke:var(--line)}
.legend{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:13px}
.legend i,.tip i{display:inline-block;width:16px;height:2px;margin-right:6px;vertical-align:middle}
.tip{position:absolute;top:0;pointer-events:none;background:var(--card);border:1px solid var(--line);
border-radius:6px;padding:6px 9px;font-size:12px;white-space:nowrap;display:none}
.tip b{font-variant-numeric:tabular-nums;margin-right:6px}
td.num,th.num{text-align:right}
@media (max-width:560px){.chart text{font-size:20px}}
"""
_JS = """
document.querySelectorAll('.chart').forEach(function(box){
  var d=JSON.parse(box.querySelector('script').textContent),svg=box.querySelector('svg'),tip=box.querySelector('.tip'),
      line=svg.querySelector('.cross'),i=d.dates.length-1;
  function show(k){
    i=Math.max(0,Math.min(d.dates.length-1,k));
    var x=d.x0+(d.x1-d.x0)*i/Math.max(1,d.dates.length-1);
    line.setAttribute('x1',x);line.setAttribute('x2',x);line.style.display='';
    tip.textContent='';
    var h=document.createElement('div');h.textContent=d.dates[i];tip.appendChild(h);
    d.series.forEach(function(s){
      var r=document.createElement('div'),key=document.createElement('i'),b=document.createElement('b');
      key.style.background=s.color;b.textContent='$'+Math.round(s.values[i]).toLocaleString('en-US');
      r.appendChild(key);r.appendChild(b);r.appendChild(document.createTextNode(s.name));tip.appendChild(r);
    });
    tip.style.display='block';
    var px=x/d.w*svg.clientWidth,w=tip.offsetWidth;
    tip.style.left=Math.max(0,Math.min(svg.clientWidth-w,px>svg.clientWidth/2?px-w-10:px+10))+'px';
  }
  function hide(){tip.style.display='none';line.style.display='none';}
  svg.addEventListener('pointermove',function(e){
    var r=svg.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*d.w;
    show(Math.round((x-d.x0)/(d.x1-d.x0)*(d.dates.length-1)));
  });
  svg.addEventListener('pointerleave',hide);svg.addEventListener('blur',hide);
  svg.addEventListener('focus',function(){show(i);});
  svg.addEventListener('keydown',function(e){
    var step=Math.max(1,Math.round(d.dates.length/50));
    if(e.key==='ArrowLeft'){show(i-step);e.preventDefault();}
    if(e.key==='ArrowRight'){show(i+step);e.preventDefault();}
  });
});
"""


def _p(x: float, nd: int = 1) -> str:
    return f"{x:+.{nd}%}"


def _money(x: float) -> str:
    return f"${x:,.0f}"


def _ticks(lo: float, hi: float, log: bool) -> list[float]:
    if log:
        out = [m * 10.0**k for k in range(int(math.log10(lo)) - 1, int(math.log10(hi)) + 2) for m in (1, 3)]
        out = [t for t in out if lo <= t <= hi]
        return out if len(out) <= 6 else out[::2]
    raw = (hi - lo) / 4 or 1.0
    mag = 10.0 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s - raw))
    return [t for t in np.arange(math.ceil(lo / step) * step, hi + 1e-9, step).tolist()]


def line_chart(days: Sequence[date], series: Sequence[tuple[str, str, Sequence[float]]], alt: str, log: bool = False) -> str:
    """One dollar axis, up to three lines, crosshair tooltip. ``series`` = (name, CSS colour, values)."""
    n = len(days)
    if n < 2:
        return ""
    keep = sorted({round(k) for k in np.linspace(0, n - 1, min(n, 420)).tolist()})
    vals = [[float(v[k]) for k in keep] for _, _, v in series]
    lo, hi = min(map(min, vals)), max(map(max, vals))
    pad = 0.0 if log else (hi - lo) * 0.05 or hi * 0.01
    lo, hi = lo - pad, hi + pad
    w, h, x0, x1, y0, y1 = 1000.0, 340.0, 78.0, 990.0, 12.0, 306.0

    def fy(v: float) -> float:
        t = (math.log(v / lo) / math.log(hi / lo)) if log else (v - lo) / (hi - lo)
        return y1 - t * (y1 - y0)

    def fx(k: int) -> float:
        return x0 + (x1 - x0) * k / (len(keep) - 1)

    svg = [f'<svg viewBox="0 0 {w:g} {h:g}" role="img" tabindex="0" aria-label="{_e(alt)}">']
    for t in _ticks(lo, hi, log):
        svg.append(f'<line class="gridline" x1="{x0:g}" x2="{x1:g}" y1="{fy(t):.1f}" y2="{fy(t):.1f}"/>'
                   f'<text x="{x0 - 8:g}" y="{fy(t) + 4:.1f}" text-anchor="end">{_money(t)}</text>')
    for j in range(5):
        k = round(j * (len(keep) - 1) / 4)
        d = days[keep[k]]
        label = f"{d:%b %Y}" if (days[-1] - days[0]).days > 300 else f"{d.day} {d:%b}"
        anchor = "start" if j == 0 else "end" if j == 4 else "middle"
        svg.append(f'<text x="{fx(k):.1f}" y="{h - 8:g}" text-anchor="{anchor}">{label}</text>')
    for (_, color, _v), v in reversed(list(zip(series, vals))):
        pts = " ".join(f"{fx(k):.1f},{fy(y):.1f}" for k, y in enumerate(v))
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
    svg.append(f'<line class="cross" y1="{y0:g}" y2="{y1:g}" stroke="var(--muted)" style="display:none"/></svg>')
    data = {"w": w, "x0": x0, "x1": x1, "dates": [f"{days[k]}" for k in keep],
            "series": [{"name": s[0], "color": s[1], "values": [round(x, 2) for x in v]} for s, v in zip(series, vals)]}
    blob = json.dumps(data).replace("<", "\\u003c")
    legend = "".join(f'<span><i style="background:{c}"></i>{_e(nm)}</span>' for nm, c, _ in series)
    return (f'<div class="legend">{legend}</div><div class="chart">{"".join(svg)}<div class="tip"></div>'
            f'<script type="application/json">{blob}</script></div>')


def _page(title: str, body: str, standalone: bool) -> str:
    style = f"<style>{_CSS}{_CHART_CSS}</style>"
    script = f"<script>{_JS}</script>"
    if not standalone:
        return (f'<title>{title}</title>\n<meta name="claude:viewport-fit-sides" content="cover">\n{style}\n'
                f"<main>{body}</main>\n{script}\n")
    return ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
            f"<title>{title}</title>{style}</head>\n<body><main>{body}</main>{script}</body></html>\n")


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    th = "".join(f'<th class="{"num" if i else ""}">{_e(h)}</th>' for i, h in enumerate(head))
    tr = "".join("<tr>" + "".join(f'<td class="{"num" if i else ""}">{_e(c)}</td>' for i, c in enumerate(r)) + "</tr>"
                 for r in rows)
    return f'<div class="scroll"><table><tr>{th}</tr>{tr}</table></div>'


def _section(r: SimResult) -> str:
    s, b, m = r.strategy, r.benchmark, r.lazy_mix
    k = skill_rank(r)
    log = max(r.benchmark_curve) / min(r.benchmark_curve) > 8
    chart = line_chart(r.days, [("The method", "var(--s1)", r.strategy_curve),
                                ("Simply holding", "var(--s2)", r.benchmark_curve),
                                ("Lazy mix", "var(--s3)", r.mix_curve)],
                       f"Value of {_money(r.starting_cash)} over time: the method, simply holding, and the lazy mix", log)
    main = _table(["", "The method", "Simply holding", "Lazy mix"], [
        ["Return per year", _p(s.cagr), _p(b.cagr), _p(m.cagr)],
        ["Total return", _p(s.total), _p(b.total), _p(m.total)],
        ["Worst drop", _p(s.max_drawdown), _p(b.max_drawdown), _p(m.max_drawdown)],
        ["Return per unit of risk (Sharpe)", f"{s.sharpe:.2f}", f"{b.sharpe:.2f}", f"{m.sharpe:.2f}"]])
    luck = [f"Statistical strength of the gap: {r.lead_t:.1f}. "
            + ("Beyond -2, so falling behind was not just bad luck." if r.lead_t <= -2
               else "About 2 is the usual minimum before ruling out luck.")]
    if r.shift_leads:
        luck.append(f"Starting on {len(r.shift_leads)} other days changed the yearly lead over holding to anywhere from "
                    f"{_p(r.shift_leads[0])} to {_p(r.shift_leads[-1])}.")
    if k is not None:
        luck.append(f"Picking random index stocks with the same exits made {_p(float(np.median(r.random_cagrs)))} a year "
                    f"in the middle run. The method's picks beat {k:.0%} of {len(r.random_cagrs)} such runs.")
    costs = _table(["Return per year", "The method"], [
        ["With no trading costs", _p(r.no_cost_cagr)], ["With the costs used here", _p(s.cagr)],
        ["Plus 0.25% currency conversion on every buy and sell", _p(r.fx_cagr)]])
    odds = _table(["After", "Bad case (1 in 20)", "Middle", "Good case (1 in 20)", "Holding, middle", "Chance of a loss",
                   "Chance of beating holding"],
                  [[f"{o.years:.0f} year{'s' if o.years > 1 else ''}", _p(o.p5, 0), _p(o.p50, 0), _p(o.p95, 0),
                    _p(o.bench_p50, 0), chance(o.prob_loss), chance(o.prob_beat_benchmark)] for o in r.outcomes])
    years = _table(["Year", "The method", "Simply holding"],
                   [[str(y.year), _p(y.strategy), _p(y.benchmark)] for y in reversed(r.years)])
    exits = ", ".join(f"{k} {v}" for k, v in r.exits.items())
    return f"""
<h2>{_e(r.label[0].upper() + r.label[1:])}</h2>
<div class="sub">{r.start:%B %Y} to {r.end:%B %Y}. Compared with {_e(r.benchmark_label)}.</div>
<div class="card"><p class="verdict">{_e(verdict(r))}</p>{chart}
{'<p class="sub">Each step up the scale is a multiplication, so equal slopes mean equal growth rates.</p>' if log else ''}
{main}
<p class="sub">The lazy mix keeps {r.exposure:.0%} of the account in the benchmark and the rest in cash, matching the
method's average amount invested.</p></div>
<div class="card"><h3>Could it be luck?</h3>{_li(luck)}</div>
<div class="card"><h3>What costs do to it</h3>{costs}
<p class="sub">{r.n_trades} trades, {r.win_rate:.0%} winners, {_money(r.costs_paid)} paid in costs. Exits: {_e(exits)}.</p></div>
<div class="card"><h3>If the future looks like this period</h3>{odds}
<p class="sub">From 5,000 reshuffles of real stretches of this period. It can't include events the period didn't have, so
the bad cases are too mild.</p></div>
<div class="card"><h3>What this test leaves out</h3>{_li(r.notes)}</div>
<details class="card"><summary>Year by year</summary>{years}</details>"""


def render_simulation(results: Sequence[SimResult], settings: Settings, costs: Costs, standalone: bool = True) -> str:
    rk = settings.stocks.risk
    target = f"a profit target {rk.take_profit_r:g} times the risk" if rk.take_profit_r else "no profit target"
    body = f"""
<h1>Stock method simulation</h1>
<div class="sub">Simulated trades on real past prices, {_money(settings.stocks.starting_cash)} starting account</div>
{''.join(_section(r) for r in results)}
<h2>The rules tested</h2><div class="card">{_li([
        "Buy only stocks above their 200-day average, with the 50-day average also above it and a positive year.",
        f"Up to {rk.max_positions} stocks, each at most {rk.max_position_pct:.0%} of the account, risking at most "
        f"{rk.risk_per_trade_pct:.0%} per trade. Cash only.",
        f"Exits: a stop {rk.stop_atr_multiple:g} times the stock's daily range below the price, a trailing stop, "
        f"{target}, or {rk.max_hold_days} days.",
        f"Costs: ${costs.commission:g} per order, plus {costs.slippage_bps / 100:g}% worse prices"
        + (f" and {costs.fx_bps / 100:g}% currency conversion" if costs.fx_bps else "") + " on every trade."])}</div>
<footer>Past results on a small sample. Not investment advice.</footer>"""
    return _page("Stock Method Simulation", body, standalone)


def render_record(rec: Record, standalone: bool = True) -> str:
    status, checks = pass_mark(rec)
    s, start = rec.state, rec.rules.starting_cash
    days = [d for d, _ in s.curve]
    mine, fund = [v for _, v in s.curve], [v for _, v in rec.benchmark.curve]
    icon = {None: ("Not yet", ""), True: ("Yes", "good"), False: ("No", "bad")}
    marks = "".join(f"<tr><td>{_e(c.name)}</td><td>{_e(c.detail)}</td><td class='{icon[c.passed][1]}'>"
                    f"{icon[c.passed][0]}</td></tr>" for c in checks)
    chart = line_chart(days, [("Paper account", "var(--s1)", mine), (f"{rec.benchmark.ticker} index fund", "var(--s2)", fund)],
                       "Paper account against the index fund, in dollars") or \
        '<p class="sub">The chart appears after the second trading day.</p>'
    hold = _table(["Stock", "Shares", "Paid", "Last", "Gain", "Stop", "Target"],
                  [[h.ticker, str(h.shares), f"{h.entry:.2f}", f"{h.last:.2f}", _p(h.last / h.entry - 1), f"{h.stop:.2f}",
                    f"{h.target:.2f}" if h.target else "-"] for h in s.holdings.values()]) if s.holdings else \
        '<p class="sub">None.</p>'
    orders = _li([f"Buy {c.ticker} (score {c.score:+.2f})" for c in s.pending]) or \
        '<p class="sub">None: no stock met the buy rules, or buying is paused because the VIX is high or unknown.</p>'
    trades = _table(["Stock", "Bought", "Sold", "Shares", "Result", "Why"],
                    [[t.ticker, str(t.entry_day), str(t.exit_day), str(t.shares), f"{t.pnl:+,.2f}", t.reason]
                     for t in reversed(s.trades[-40:])]) if s.trades else '<p class="sub">None yet.</p>'
    warn = f'<div class="banner">Some prices were missing on the last run: {_e("; ".join(rec.problems))}</div>' \
        if rec.problems else ""
    body = f"""
<h1>Paper trading record</h1>
<div class="sub">Simulated trades on real prices. Started {rec.started:%d %B %Y}, updated to the close of
{(s.last_day or rec.started):%d %B %Y}. No real money, no broker connected.</div>{warn}
<div class="kpis">{_kpi("Paper account", _money(s.equity))}{_kpi("Its return", _p(s.equity / start - 1))}
{_kpi(f"{rec.benchmark.ticker} index fund", _p(fund[-1] / start - 1))}{_kpi("Cash", _money(s.cash))}
{_kpi("Pass mark", status, {"Passed": "good", "Failed": "bad"}.get(status, ""))}</div>
<h2>Against an index fund</h2><div class="card">{chart}</div>
<h2>Orders for the next open</h2><div class="card">{orders}<p class="sub">Simulated at the next opening price, best score
first, if there is room and cash.</p></div>
<h2>Holding now</h2><div class="card">{hold}</div>
<h2>The pass mark, set before the test began</h2><div class="card scroll"><table>{marks}</table>
<p class="sub">Six months is short. A pass is a reason to keep testing, not proof.</p></div>
<h2>Closed trades</h2><div class="card">{trades}</div>
<footer>The rules, stock list and costs were frozen on {rec.started:%d %B %Y}: ${rec.costs.commission:g} per order,
{rec.costs.slippage_bps / 100:g}% slippage and {rec.costs.fx_bps / 100:g}% currency conversion on every trade. Dividends are
included, tax is not. Prices: Tiingo. Not investment advice.</footer>"""
    return _page("Paper Trading Record", body, standalone)
