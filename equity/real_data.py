"""
Real daily prices and point-in-time index membership for the simulator.

* ``sp500_5y``: daily bars for 505 S&P 500 stocks, Feb 2013 to Feb 2018 (the public "S&P 500 stock
  data" set, from Plotly's datasets repository). Split-adjusted, dividends NOT included. It lists the
  index as of early 2018, so companies that left earlier are missing: some survivorship bias remains.
* Membership intervals (github.com/fja05680/sp500, MIT licence): which tickers were in the S&P 500 on
  each day, so a stock can only be bought while it was really in the index.
* Any FRED index (NASDAQCOM goes back to 1971), closes only.

Files are cached under data/market/ (git-ignored). Cleaning is deliberately small and explicit: see
``clean_bars`` and ``DISTRIBUTIONS``.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import httpx

from core.schemas import Bar

SP500_5Y_URL = "https://raw.githubusercontent.com/plotly/datasets/master/all_stocks_5yr.csv"
MEMBERSHIP_URL = "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Ticker%20Intervals.csv"

# Spin-offs and special payouts the dataset does not adjust for. Holders received the difference in
# shares or cash, so the overnight drop is not a loss: earlier prices are scaled to remove it.
DISTRIBUTIONS: tuple[tuple[str, str], ...] = (
    ("A", "2014-11-03"), ("ARNC", "2016-11-01"), ("BAX", "2015-07-01"), ("BHGE", "2017-07-05"),
    ("CAG", "2016-11-10"), ("DHR", "2016-07-05"), ("DISCA", "2014-08-07"), ("DISCK", "2014-08-07"),
    ("EBAY", "2015-07-20"), ("HPE", "2017-04-03"), ("HPE", "2017-09-01"), ("IR", "2013-12-02"),
    ("NI", "2015-07-02"), ("SYMC", "2016-03-04"), ("VNO", "2017-07-18"), ("XRX", "2017-01-03"),
    ("YUM", "2016-11-01"),
)


@dataclass(frozen=True)
class Membership:
    intervals: dict[str, tuple[tuple[date, date | None], ...]]

    @classmethod
    def parse(cls, text: str) -> "Membership":
        out: dict[str, list[tuple[date, date | None]]] = {}
        for row in csv.DictReader(io.StringIO(text)):
            end = date.fromisoformat(row["end_date"]) if row["end_date"] else None
            out.setdefault(row["ticker"], []).append((date.fromisoformat(row["start_date"]), end))
        return cls({t: tuple(v) for t, v in out.items()})

    def contains(self, ticker: str, day: date) -> bool:
        return any(a <= day and (b is None or day < b) for a, b in self.intervals.get(ticker, ()))

    def ever_between(self, start: date, end: date) -> set[str]:
        return {t for t, iv in self.intervals.items() if any(a <= end and (b is None or b > start) for a, b in iv)}


def clean_bars(bars: list[Bar]) -> list[Bar]:
    """
    Repair obvious data errors only:
    * a close that jumps 15%+ and returns to within 5% of the earlier price the very next day is a
      misprint: that day is dropped;
    * an open, high or low outside the day's range is pulled back into it.
    """
    out: list[Bar] = []
    for i, b in enumerate(bars):
        if out and i + 1 < len(bars):
            prev, nxt = out[-1].close, bars[i + 1].close
            if abs(b.close / prev - 1) > 0.15 and abs(nxt / prev - 1) < 0.05:
                continue
        lo, hi = min(b.low, b.high, b.close), max(b.low, b.high, b.close)
        out.append(Bar(day=b.day, open=min(max(b.open, lo), hi), high=hi, low=lo, close=b.close, volume=b.volume))
    return out


def adjust_distributions(ticker: str, bars: list[Bar], events: Iterable[tuple[str, str]] = DISTRIBUTIONS) -> list[Bar]:
    out = bars
    for t, d in events:
        if t != ticker:
            continue
        day = date.fromisoformat(d)
        i = next((k for k, b in enumerate(out) if b.day == day), 0)
        if i == 0:
            continue
        f = out[i].open / out[i - 1].close
        out = [Bar(day=b.day, open=b.open * f, high=b.high * f, low=b.low * f, close=b.close * f, volume=b.volume)
               for b in out[:i]] + out[i:]
    return out


def parse_sp500_5y(text: str) -> dict[str, list[Bar]]:
    raw: dict[str, list[Bar]] = {}
    for r in csv.DictReader(io.StringIO(text)):
        if not (r["open"] and r["high"] and r["low"] and r["close"]):
            continue
        raw.setdefault(r["Name"], []).append(Bar(day=date.fromisoformat(r["date"]), open=float(r["open"]),
                                                 high=float(r["high"]), low=float(r["low"]), close=float(r["close"]),
                                                 volume=int(float(r["volume"] or 0))))
    return {t: adjust_distributions(t, clean_bars(sorted(v, key=lambda b: b.day))) for t, v in raw.items()}


def _cached(url: str, path: Path, max_age_days: float | None = None) -> str:
    import time

    fresh = path.exists() and (max_age_days is None or time.time() - path.stat().st_mtime < max_age_days * 86400)
    if not fresh:
        r = httpx.get(url, timeout=120, follow_redirects=True)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(r.text, encoding="utf-8")
    return path.read_text(encoding="utf-8")


def load_sp500_5y(cache: Path) -> dict[str, list[Bar]]:
    return parse_sp500_5y(_cached(SP500_5Y_URL, cache / "all_stocks_5yr.csv"))


def load_membership(cache: Path) -> Membership:
    return Membership.parse(_cached(MEMBERSHIP_URL, cache / "sp500_intervals.csv", max_age_days=30))


def load_fred_index(series: str, scale: float) -> list[Bar]:
    """A FRED index as close-only bars, divided by ``scale`` so whole units fit a small account."""
    from research.public_data import fetch_fred

    return [Bar(day=date.fromisoformat(d), open=v / scale, high=v / scale, low=v / scale, close=v / scale, volume=0)
            for d, v in fetch_fred((series,))[series]]
