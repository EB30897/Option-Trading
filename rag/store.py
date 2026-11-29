"""
Single-file vector + keyword store on SQLite (no server, no extra dependency).

* ``chunks_fts`` is an FTS5 index (Porter stemming) giving BM25 keyword search.
* Embeddings are float32 BLOBs, searched by brute-force cosine in numpy. That is
  exact and fast up to a few hundred thousand chunks; swap in FAISS/Chroma behind
  the same ``dense_search`` signature if you outgrow it.
* Each chunk records which embedding model produced its vector; dense search only
  uses vectors from the active model (re-embed with ``python -m rag reindex``).
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY, ticker TEXT, form TEXT, filed TEXT, url TEXT, title TEXT, source TEXT,
    n_chunks INTEGER, ingested_at TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT NOT NULL, ordinal INTEGER NOT NULL,
    section TEXT, header TEXT, text TEXT NOT NULL, n_words INTEGER, embedding BLOB, embed_model TEXT,
    UNIQUE (doc_id, ordinal)
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(header, text, content='chunks', content_rowid='chunk_id',
    tokenize='porter unicode61');
CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(doc_id);
"""

_STOP = {
    "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "is", "are", "was", "were", "be", "by", "with",
    "what", "which", "who", "how", "does", "do", "did", "it", "its", "that", "this", "as", "at", "from", "any",
    "about", "their", "there", "they", "has", "have", "had", "will", "would", "can", "could", "company", "s",
}


@dataclass(frozen=True)
class StoredChunk:
    chunk_id: int
    doc_id: str
    ordinal: int
    section: str
    header: str
    text: str
    ticker: str
    form: str
    filed: str
    url: str
    title: str


@dataclass(frozen=True)
class Filters:
    ticker: str | None = None
    forms: tuple[str, ...] | None = None
    since: str | None = None  # ISO date, inclusive

    def sql(self, alias: str = "d") -> tuple[str, list[object]]:
        clauses: list[str] = []
        params: list[object] = []
        if self.ticker:
            clauses.append(f"{alias}.ticker = ?")
            params.append(self.ticker.upper())
        if self.forms:
            clauses.append(f"{alias}.form IN ({','.join('?' * len(self.forms))})")
            params.extend(self.forms)
        if self.since:
            clauses.append(f"{alias}.filed >= ?")
            params.append(self.since)
        return (" AND " + " AND ".join(clauses)) if clauses else "", params


def fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 OR-query of quoted terms (BM25 ranks by overlap)."""
    terms = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 1]
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(terms)) or '""'


class RagStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(_SCHEMA)
        self._dense_cache: dict[str, tuple[NDArray[np.int64], NDArray[np.float32]]] = {}

    def has_document(self, doc_id: str) -> bool:
        return self.conn.execute("SELECT 1 FROM documents WHERE doc_id=?", (doc_id,)).fetchone() is not None

    def add_document(self, doc_id: str, meta: dict[str, str], chunks: list[tuple[int, str, str, str]],
                     embeddings: NDArray[np.float32] | None, embed_model: str) -> int:
        """chunks: (ordinal, section, header, text)."""
        with self.conn:
            self.conn.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT chunk_id FROM chunks WHERE doc_id=?)", (doc_id,))
            self.conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            self.conn.execute(
                "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?,?)",
                (doc_id, meta.get("ticker", "").upper(), meta.get("form", ""), meta.get("filed", ""), meta.get("url", ""),
                 meta.get("title", ""), meta.get("source", ""), len(chunks), datetime.now(timezone.utc).isoformat()))
            for i, (ordinal, section, header, text) in enumerate(chunks):
                blob = embeddings[i].astype(np.float32).tobytes() if embeddings is not None else None
                cur = self.conn.execute(
                    "INSERT INTO chunks (doc_id, ordinal, section, header, text, n_words, embedding, embed_model) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (doc_id, ordinal, section, header, text, len(text.split()), blob, embed_model if blob else None))
                self.conn.execute("INSERT INTO chunks_fts (rowid, header, text) VALUES (?,?,?)", (cur.lastrowid, header, text))
        self._dense_cache.clear()
        return len(chunks)

    def set_embeddings(self, ids: list[int], vecs: NDArray[np.float32], model: str) -> None:
        with self.conn:
            self.conn.executemany("UPDATE chunks SET embedding=?, embed_model=? WHERE chunk_id=?",
                                  [(v.astype(np.float32).tobytes(), model, int(i)) for i, v in zip(ids, vecs)])
        self._dense_cache.clear()

    # ---- search ------------------------------------------------------------------------

    def bm25_search(self, query: str, k: int, filters: Filters = Filters()) -> list[tuple[int, float]]:
        where, params = filters.sql()
        sql = ("SELECT c.chunk_id, bm25(chunks_fts, 2.0, 1.0) AS score FROM chunks_fts "
               "JOIN chunks c ON c.chunk_id = chunks_fts.rowid JOIN documents d ON d.doc_id = c.doc_id "
               f"WHERE chunks_fts MATCH ?{where} ORDER BY score LIMIT ?")
        rows = self.conn.execute(sql, [fts_query(query), *params, k]).fetchall()
        return [(int(r[0]), -float(r[1])) for r in rows]  # FTS5 bm25: lower is better

    def _dense_matrix(self, model: str, filters: Filters) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        key = f"{model}|{filters}"
        if key not in self._dense_cache:
            where, params = filters.sql()
            rows = self.conn.execute(
                "SELECT c.chunk_id, c.embedding FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
                f"WHERE c.embed_model = ?{where}", [model, *params]).fetchall()
            ids = np.array([r[0] for r in rows], dtype=np.int64)
            mat = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows]) if rows else np.zeros((0, 1), np.float32)
            self._dense_cache[key] = (ids, mat)
        return self._dense_cache[key]

    def dense_search(self, qvec: NDArray[np.float32], k: int, model: str, filters: Filters = Filters()) -> list[tuple[int, float]]:
        ids, mat = self._dense_matrix(model, filters)
        if ids.size == 0:
            return []
        sims = mat @ qvec.astype(np.float32)
        top = np.argsort(-sims)[:k]
        return [(int(ids[i]), float(sims[i])) for i in top]

    def get_chunks(self, ids: list[int]) -> dict[int, StoredChunk]:
        if not ids:
            return {}
        rows = self.conn.execute(
            "SELECT c.chunk_id, c.doc_id, c.ordinal, c.section, c.header, c.text, d.ticker, d.form, d.filed, d.url, d.title "
            f"FROM chunks c JOIN documents d ON d.doc_id = c.doc_id WHERE c.chunk_id IN ({','.join('?' * len(ids))})",
            ids).fetchall()
        return {int(r[0]): StoredChunk(int(r[0]), str(r[1]), int(r[2]), *(str(x or "") for x in r[3:])) for r in rows}

    def chunks_missing_embeddings(self, model: str) -> list[tuple[int, str]]:
        rows = self.conn.execute("SELECT chunk_id, header || char(10) || text FROM chunks "
                                 "WHERE embed_model IS NULL OR embed_model != ?", (model,)).fetchall()
        return [(int(r[0]), str(r[1])) for r in rows]

    def stats(self) -> dict[str, object]:
        docs = self.conn.execute("SELECT ticker, form, COUNT(*) FROM documents GROUP BY ticker, form").fetchall()
        n = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        models = self.conn.execute("SELECT embed_model, COUNT(*) FROM chunks GROUP BY embed_model").fetchall()
        return {"chunks": n, "documents": [f"{t} {f}: {c}" for t, f, c in docs], "embeddings": dict(models)}

    def close(self) -> None:
        self.conn.close()
