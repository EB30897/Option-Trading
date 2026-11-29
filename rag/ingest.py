"""Ingestion: SEC filings and local files -> structure-aware chunks -> store (+ embeddings)."""

from __future__ import annotations

import logging
from pathlib import Path

from rag.chunking import Chunk, chunk_document
from rag.edgar import EdgarClient, Filing
from rag.embed import Embedder
from rag.store import RagStore

log = logging.getLogger("rag.ingest")


def _store_chunks(store: RagStore, embedder: Embedder, doc_id: str, meta: dict[str, str], chunks: list[Chunk]) -> int:
    if not chunks:
        return 0
    vecs = embedder.embed([c.for_index() for c in chunks], "document")
    return store.add_document(doc_id, meta, [(c.ordinal, c.section, c.header, c.text) for c in chunks], vecs, embedder.name)


async def ingest_filing(store: RagStore, embedder: Embedder, edgar: EdgarClient, f: Filing, force: bool = False) -> int:
    if store.has_document(f.doc_id) and not force:
        return 0
    raw = await edgar.fetch(f)
    header = f"{f.ticker} {f.form} filed {f.filed.isoformat()}"
    chunks = chunk_document(raw, header, form=f.form, is_html=f.primary_document.lower().endswith((".htm", ".html")))
    meta = {"ticker": f.ticker, "form": f.form, "filed": f.filed.isoformat(), "url": f.url,
            "title": f"{f.ticker} {f.form} {f.filed.isoformat()}", "source": "sec-edgar"}
    n = _store_chunks(store, embedder, f.doc_id, meta, chunks)
    log.info("ingested %s: %d chunks", f.doc_id, n)
    return n


async def ingest_edgar(store: RagStore, embedder: Embedder, edgar: EdgarClient, tickers: list[str],
                       forms: tuple[str, ...] = ("10-K", "10-Q", "8-K"), limit_per_form: int = 2) -> dict[str, int]:
    out: dict[str, int] = {}
    for t in tickers:
        total = 0
        for f in await edgar.filings(t, forms, limit_per_form):
            try:
                total += await ingest_filing(store, embedder, edgar, f)
            except Exception as exc:  # noqa: BLE001 - skip one bad filing, keep going
                log.warning("skip %s: %r", f.doc_id, exc)
        out[t] = total
    return out


def ingest_file(store: RagStore, embedder: Embedder, path: Path, ticker: str = "", form: str = "doc",
                filed: str = "") -> int:
    raw = path.read_text(encoding="utf-8", errors="replace")
    is_html = path.suffix.lower() in (".htm", ".html")
    header = " ".join(x for x in (ticker, form, f"({path.name})") if x)
    chunks = chunk_document(raw, header, form=form, is_html=is_html)
    meta = {"ticker": ticker, "form": form, "filed": filed, "url": str(path), "title": path.name, "source": "file"}
    return _store_chunks(store, embedder, f"file:{path.resolve()}", meta, chunks)


def reindex(store: RagStore, embedder: Embedder, batch: int = 256) -> int:
    todo = store.chunks_missing_embeddings(embedder.name)
    for start in range(0, len(todo), batch):
        part = todo[start:start + batch]
        store.set_embeddings([i for i, _ in part], embedder.embed([t for _, t in part], "document"), embedder.name)
    return len(todo)
