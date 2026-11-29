"""
Free public series from FRED (no key needed for the CSV endpoint).

    VIXCLS   CBOE VIX close (30-day implied vol of the S&P 500), since 1990
    VXVCLS   CBOE 3-month VIX (VIX3M), since 2007
    SP500    S&P 500 index close (FRED licence: last 10 years only)
    DTB3     3-month T-bill secondary-market rate (percent)
"""

from __future__ import annotations

import csv
import io
import time

import httpx

from research.db import ResearchDB

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
DEFAULT_SERIES = ("VIXCLS", "VXVCLS", "SP500", "DTB3")


def parse_fred_csv(text: str) -> list[tuple[str, float]]:
    rows = []
    reader = csv.reader(io.StringIO(text))
    next(reader, None)  # header
    for row in reader:
        if len(row) < 2 or row[1] in ("", "."):
            continue  # FRED marks holidays/missing with "."
        try:
            rows.append((row[0], float(row[1])))
        except ValueError:
            continue
    return rows


def _get(url: str, params: dict[str, str], timeout: float, attempts: int = 4) -> str:
    """GET with a fresh connection per attempt and exponential backoff (FRED drops keep-alives)."""
    last: Exception | None = None
    for i in range(attempts):
        try:
            # NB: FRED drops connections from some custom User-Agents; use the client default.
            r = httpx.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r.text
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            last = exc
            time.sleep(2**i)
    raise RuntimeError(f"GET {url} {params} failed after {attempts} attempts: {last!r}")


def fetch_fred(series_ids: tuple[str, ...] = DEFAULT_SERIES, timeout: float = 60.0) -> dict[str, list[tuple[str, float]]]:
    return {sid: parse_fred_csv(_get(FRED_CSV, {"id": sid}, timeout)) for sid in series_ids}


def collect_fred(db: ResearchDB, series_ids: tuple[str, ...] = DEFAULT_SERIES) -> dict[str, int]:
    data = fetch_fred(series_ids)
    return {sid: db.upsert("series", [("fred", sid, d, v) for d, v in rows]) for sid, rows in data.items()}
