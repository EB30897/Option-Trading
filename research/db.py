"""
Research database: everything needed to look for (and falsify) trading edges.

The point is to accumulate the data that is normally expensive to buy: a daily
volatility-surface history per ticker (ATM IV per expiry, 25-delta skew, 30-day
constant-maturity IV), plus scored headlines and corporate events, all keyed so
they can be joined to forward returns. Run the collector once per trading day,
after the close.

Tables
------
series     (source, series_id, day, value)          free public series (FRED: VIX, VIX3M, SPX, T-bills)
bars       (ticker, day, open, high, low, close, volume)
surface    (ticker, day, expiration, dte, atm_iv, put25_iv, call25_iv, rr25, bf25, spot, n_quotes)
           expiration = '' and dte = 30 is the 30-day constant-maturity row
headlines  (news_id, ticker, published_at, day, headline, source, polarity, catalyst, impact)
events     (ticker, day, kind, detail)                earnings dates, SEC 8-K items, ...
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path

import pandas as pd

_SCHEMA = """
CREATE TABLE IF NOT EXISTS series (
    source TEXT NOT NULL, series_id TEXT NOT NULL, day TEXT NOT NULL, value REAL NOT NULL,
    PRIMARY KEY (source, series_id, day)
);
CREATE TABLE IF NOT EXISTS bars (
    ticker TEXT NOT NULL, day TEXT NOT NULL, open REAL, high REAL, low REAL, close REAL NOT NULL, volume INTEGER,
    PRIMARY KEY (ticker, day)
);
CREATE TABLE IF NOT EXISTS surface (
    ticker TEXT NOT NULL, day TEXT NOT NULL, expiration TEXT NOT NULL, dte INTEGER NOT NULL,
    atm_iv REAL, put25_iv REAL, call25_iv REAL, rr25 REAL, bf25 REAL, spot REAL, n_quotes INTEGER,
    PRIMARY KEY (ticker, day, expiration)
);
CREATE TABLE IF NOT EXISTS headlines (
    news_id TEXT PRIMARY KEY, ticker TEXT NOT NULL, published_at TEXT NOT NULL, day TEXT NOT NULL,
    headline TEXT NOT NULL, source TEXT, polarity REAL, catalyst TEXT, impact REAL
);
CREATE TABLE IF NOT EXISTS events (
    ticker TEXT NOT NULL, day TEXT NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (ticker, day, kind, detail)
);
CREATE INDEX IF NOT EXISTS ix_surface_day ON surface(day);
CREATE INDEX IF NOT EXISTS ix_headlines_ticker_day ON headlines(ticker, day);
"""


class ResearchDB:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(_SCHEMA)

    def upsert(self, table: str, rows: Iterable[Sequence[object]]) -> int:
        rows = list(rows)
        if not rows:
            return 0
        marks = ",".join("?" * len(rows[0]))
        with self.conn:
            self.conn.executemany(f"INSERT OR REPLACE INTO {table} VALUES ({marks})", rows)
        return len(rows)

    def frame(self, sql: str, params: Sequence[object] = ()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.conn, params=list(params))

    # ---- typed accessors ---------------------------------------------------------------

    def series(self, series_id: str, source: str = "fred") -> pd.Series:
        df = self.frame("SELECT day, value FROM series WHERE source=? AND series_id=? ORDER BY day",
                        (source, series_id))
        return pd.Series(df["value"].to_numpy(), index=pd.to_datetime(df["day"]), name=series_id)

    def closes(self, ticker: str) -> pd.Series:
        df = self.frame("SELECT day, close FROM bars WHERE ticker=? ORDER BY day", (ticker,))
        return pd.Series(df["close"].to_numpy(), index=pd.to_datetime(df["day"]), name=ticker)

    def counts(self) -> dict[str, int]:
        return {t: int(self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
                for t in ("series", "bars", "surface", "headlines", "events")}

    def collected_days(self) -> list[date]:
        rows = self.conn.execute("SELECT DISTINCT day FROM surface ORDER BY day").fetchall()
        return [date.fromisoformat(r[0]) for r in rows]

    def close(self) -> None:
        self.conn.close()
