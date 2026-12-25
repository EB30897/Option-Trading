"""
Live monitor: follows the paper account on real prices while the US market is open.

    python -m equity.live            # then open http://localhost:8765

Leave it running. It asks for prices every two minutes in market hours, sleeps when the market is
closed, and carries on by itself the next day. It only watches: decisions are still made once a day
after the close, because those are the rules that were tested, and it cannot send an order.

The official record is the one GitHub keeps on the ``paper-record`` branch. If that doesn't exist,
the monitor keeps a record on this computer and updates it after each close.
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
import threading
import webbrowser
from collections.abc import Mapping
from datetime import datetime, time, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from config.settings import Settings, load_settings
from core import clock
from data_feeds.tiingo import LiveQuote, TiingoEod
from equity.paper_record import Record, _run, load, save
from reporting.html_report import _CSS

NEW_YORK = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[1]
MIN_POLL = 90  # seconds; Tiingo's free plan allows about 50 requests an hour


class HoldingView(BaseModel):
    ticker: str
    shares: int
    price: float
    day_change: float
    gain: float
    stop: float
    target: float | None
    to_stop: float  # how far the price is above the stop
    note: str = ""


class WatchView(BaseModel):
    ticker: str
    price: float
    day_change: float


class LiveView(BaseModel):
    market: str
    checked_at: datetime | None = None  # last successful price check
    problem: str = ""
    record_from: str = ""
    record_day: str = ""
    account: float | None = None
    account_day: float | None = None
    account_total: float | None = None
    fund: str = ""
    fund_day: float | None = None
    fund_total: float | None = None
    cash: float | None = None
    holdings: list[HoldingView] = []
    pending: list[str] = []
    watch: list[WatchView] = []
    events: list[str] = []  # newest first


def market_open(now: datetime) -> bool:
    ny = now.astimezone(NEW_YORK)
    return ny.weekday() < 5 and time(9, 30) <= ny.time() < time(16, 0)


def market_text(now: datetime, quotes: Mapping[str, LiveQuote]) -> str:
    if not market_open(now):
        return "US market closed"
    ny_day = now.astimezone(NEW_YORK).date()
    if quotes and all(q.at.astimezone(NEW_YORK).date() < ny_day for q in quotes.values()):
        return "No trades yet today (possibly a US holiday)"
    return "US market open"


def build_view(rec: Record, quotes: Mapping[str, LiveQuote], now: datetime) -> LiveView:
    """The recorded account at the latest prices. Quotes from days already in the record are ignored."""
    s, start = rec.state, rec.rules.starting_cash
    done = s.last_day or rec.started
    fresh = {t: q for t, q in quotes.items() if q.at.astimezone(NEW_YORK).date() > done}
    holdings = []
    value = s.cash
    for h in s.holdings.values():
        q = fresh.get(h.ticker)
        price = q.last if q else h.last
        value += h.shares * price
        note = "" if q else "last close"
        if q and (q.low or q.last) <= h.stop:
            note = "touched its stop"
        elif q and h.target is not None and (q.high or q.last) >= h.target:
            note = "touched its target"
        holdings.append(HoldingView(ticker=h.ticker, shares=h.shares, price=price, gain=price / h.entry - 1,
                                    day_change=price / q.prev_close - 1 if q else 0.0, stop=h.stop, target=h.target,
                                    to_stop=price / h.stop - 1, note=note))
    bm = rec.benchmark
    fq = fresh.get(bm.ticker)
    fund_value = bm.units * (fq.last if fq else bm.last)
    return LiveView(
        market=market_text(now, quotes), record_day=str(done), account=round(value, 2),
        account_day=value / s.equity - 1, account_total=value / start - 1, fund=bm.ticker,
        fund_day=fq.last / fq.prev_close - 1 if fq else 0.0, fund_total=fund_value / start - 1, cash=round(s.cash, 2),
        holdings=sorted(holdings, key=lambda x: x.to_stop), pending=[c.ticker for c in s.pending],
        watch=sorted((WatchView(ticker=t, price=q.last, day_change=q.last / q.prev_close - 1)
                      for t, q in quotes.items() if t != bm.ticker), key=lambda x: -x.day_change))


def github_record(root: Path = ROOT) -> Record | None:
    """The official record from GitHub, or None if there isn't one yet. Doesn't touch your files."""
    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8", timeout=60)

    found = git("ls-remote", "--exit-code", "--heads", "origin", "paper-record")
    if found.returncode == 2:
        return None
    if found.returncode or git("fetch", "--quiet", "--depth", "1", "origin", "paper-record").returncode:
        raise RuntimeError("could not reach GitHub for the paper record")
    return Record.model_validate_json(git("show", "FETCH_HEAD:paper_record.json").stdout)


class Monitor:
    def __init__(self, settings: Settings, path: Path, poll: int, use_github: bool = True) -> None:
        self.settings, self.path, self.poll, self.use_github = settings, path, max(poll, MIN_POLL), use_github
        self.rec: Record | None = None
        self.record_from = ""
        self.view = LiveView(market="Starting")
        self.quotes: dict[str, LiveQuote] = {}
        self.events: list[str] = []
        self._seen: set[tuple[str, str, str]] = set()
        self._next_record = datetime.min.replace(tzinfo=timezone.utc)

    async def refresh_record(self, now: datetime) -> None:
        if now < self._next_record:
            return
        # Hourly while closed. In market hours a record can't change, so leave the request limit to live prices.
        if self.rec is not None and market_open(now):
            return
        self._next_record = now + timedelta(hours=1)
        rec = await asyncio.to_thread(github_record) if self.use_github else None
        if rec is not None:
            self.rec, self.record_from = rec, "GitHub"
            return
        rec, done = await _run(self.settings, load(self.path))
        if done:
            save(rec, self.path)
        self.rec, self.record_from = rec, "this computer"

    def note_events(self, view: LiveView, now: datetime) -> None:
        for h in view.holdings:
            key = (view.record_day, h.ticker, h.note)
            if h.note.startswith("touched") and key not in self._seen:
                self._seen.add(key)
                self.events.insert(0, f"{now.astimezone():%d %b %H:%M}  {h.ticker} {h.note}. The paper sale is recorded "
                                   "after the close.")
        del self.events[50:]

    async def tick(self, source: TiingoEod) -> None:
        now = clock.now()
        problems = []
        try:
            await self.refresh_record(now)
        except Exception as exc:  # noqa: BLE001 - keep watching; the page shows what went wrong
            problems.append(str(exc) or type(exc).__name__)
        checked = self.view.checked_at
        if market_open(now) or not self.quotes:
            test = self.rec.test if self.rec else self.settings.paper_record
            try:
                self.quotes = await source.live(sorted({test.benchmark, *test.universe,
                                                        *(self.rec.state.holdings if self.rec else ())}))
                checked = now
            except Exception as exc:  # noqa: BLE001
                problems.append(str(exc) or type(exc).__name__)
        view = build_view(self.rec, self.quotes, now) if self.rec else LiveView(market=market_text(now, self.quotes))
        self.note_events(view, now)
        self.view = view.model_copy(update={"checked_at": checked, "problem": "; ".join(problems),
                                            "record_from": self.record_from, "events": list(self.events)})

    async def run(self) -> None:
        source = TiingoEod(self.settings.paper_record.api_key_env)
        try:
            while True:
                await self.tick(source)
                await asyncio.sleep(600 if "limit" in self.view.problem else self.poll)
        finally:
            await source.aclose()


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Live Paper Account</title><style>""" + _CSS + """
td.num,th.num{text-align:right}#problem:empty{display:none}#watch{columns:12em;list-style:none;padding:0}
#watch li{display:flex;justify-content:space-between;gap:8px;padding:3px 0;font-variant-numeric:tabular-nums}
</style></head><body><main>
<h1>Live paper account</h1><div class="sub" id="status">Connecting</div><div class="banner" id="problem"></div>
<div class="kpis" id="kpis"></div>
<h2>Holding now</h2><div class="card" id="holdings"></div>
<h2>What happened</h2><div class="card" id="events"></div>
<h2>Stocks being watched, today</h2><div class="card"><ul id="watch"></ul></div>
<footer>Simulated account, real prices from the IEX exchange through Tiingo. Buying and selling decisions are made once a
day after the close. No real money, no broker connected. Not investment advice.</footer></main><script>
var last=null;
function el(tag,text,cls){var e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e;}
function pct(x){return (x>=0?'+':'')+(100*x).toFixed(2)+'%';}
function money(x){return '$'+x.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});}
function tone(x){return x>0?'good':x<0?'bad':'';}
function put(id,nodes){var b=document.getElementById(id);b.textContent='';nodes.forEach(function(n){b.appendChild(n);});}
function kpi(label,value,cls){var d=el('div',undefined,'kpi');d.appendChild(el('b',value,cls));d.appendChild(el('span',label));return d;}
function status(){
  if(!last)return;
  var t=last.market;
  if(last.checked_at)t+='. Prices checked '+new Date(last.checked_at).toLocaleTimeString();
  if(last.record_day)t+='. Record up to '+last.record_day+' from '+last.record_from;
  document.getElementById('status').textContent=t+'.';
}
function draw(v){
  last=v;status();document.getElementById('problem').textContent=v.problem;
  if(v.account!==null)put('kpis',[kpi('Paper account',money(v.account)),kpi('Since last close',pct(v.account_day),tone(v.account_day)),
    kpi('Since the start',pct(v.account_total),tone(v.account_total)),kpi(v.fund+' index fund since the start',pct(v.fund_total),tone(v.fund_total)),
    kpi('Cash',money(v.cash))]);
  var box=[];
  if(v.holdings.length){
    var wrap=el('div',undefined,'scroll'),t=el('table'),r=el('tr');
    ['Stock','Shares','Price','Today','Gain','Stop','Room above stop','Target',''].forEach(function(h,i){r.appendChild(el('th',h,i&&i<8?'num':''));});
    t.appendChild(r);
    v.holdings.forEach(function(h){
      r=el('tr');r.appendChild(el('td',h.ticker));
      [[h.shares],[h.price.toFixed(2)],[pct(h.day_change),tone(h.day_change)],[pct(h.gain),tone(h.gain)],[h.stop.toFixed(2)],
       [pct(h.to_stop),h.to_stop<0.01?'warn':''],[h.target?h.target.toFixed(2):'-']].forEach(function(c){r.appendChild(el('td',c[0],'num '+(c[1]||'')));});
      r.appendChild(el('td',h.note,h.note.indexOf('stop')>=0?'bad':''));t.appendChild(r);
    });
    wrap.appendChild(t);box.push(wrap);
  }else box.push(el('p','None.','sub'));
  if(v.pending.length)box.push(el('p','Waiting to buy at the next open, if there is room and cash: '+v.pending.join(', '),'sub'));
  put('holdings',box);
  put('events',v.events.length?v.events.map(function(e){return el('p',e);}):[el('p','No stop or target touched since the monitor started.','sub')]);
  put('watch',v.watch.map(function(w){var li=el('li');li.appendChild(el('span',w.ticker));li.appendChild(el('span',pct(w.day_change),tone(w.day_change)));return li;}));
}
function load(){fetch('/live.json').then(function(r){return r.json();}).then(draw).catch(function(){
  document.getElementById('problem').textContent='The monitor has stopped. Start it again with: python -m equity.live';});}
load();setInterval(load,10000);
</script></body></html>
"""


def make_server(mon: Monitor, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - name set by http.server
            # Only this computer: also refuse other sites that point their own name at 127.0.0.1.
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            body = {"/": (_PAGE, "text/html"), "/live.json": (mon.view.model_dump_json(), "application/json")}.get(self.path)
            if host not in ("localhost", "127.0.0.1") or body is None:
                self.send_error(404)
                return
            raw = body[0].encode()
            self.send_response(200)
            self.send_header("Content-Type", f"{body[1]}; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m equity.live")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "config.yaml")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--poll", type=int, default=120, help=f"seconds between price checks (at least {MIN_POLL})")
    ap.add_argument("--local", action="store_true", help="keep the record on this computer even if GitHub has one")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    settings = load_settings(args.config)
    mon = Monitor(settings, settings.storage.sqlite_path.parent / "paper_record.json", args.poll, not args.local)
    try:
        TiingoEod(settings.paper_record.api_key_env)
        server = make_server(mon, args.port)
    except (RuntimeError, OSError) as exc:
        print(f"live monitor not started: {exc}", file=sys.stderr)
        return 1
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://localhost:{args.port}"
    print(f"Live monitor running at {url}\nPaper only. Press Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        asyncio.run(mon.run())
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
