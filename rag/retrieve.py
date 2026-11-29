"""
Hybrid retrieval: BM25 (exact terms, tickers, item numbers) + dense (similar wording),
over one or more query variants, merged with Reciprocal Rank Fusion, then
de-duplicated and diversified.

* RRF: score(d) = sum over (ranker, variant) of 1 / (k + rank), k = 60 (Cormack et al., 2009).
  No score calibration between rankers is needed.
* Near-duplicate suppression: successive 10-Ks and 10-Qs repeat whole risk-factor
  paragraphs. Without this the top-k fills up with copies of one passage. Chunks whose
  word-shingle Jaccard similarity with a better-ranked chunk is >= ``dup_threshold`` are
  dropped. The most recent filing's copy is kept.
* Per-document cap so one long filing can't take every slot.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag.embed import Embedder
from rag.store import Filters, RagStore, StoredChunk

_W = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Hit:
    chunk: StoredChunk
    score: float
    bm25_rank: int | None
    dense_rank: int | None


def shingles(text: str, n: int = 5) -> set[int]:
    w = _W.findall(text.lower())
    return {hash(tuple(w[i:i + n])) for i in range(max(len(w) - n + 1, 1))}


def jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


class Retriever:
    def __init__(self, store: RagStore, embedder: Embedder, rrf_k: int = 60, pool: int = 50,
                 dup_threshold: float = 0.6) -> None:
        self.store = store
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.pool = pool
        self.dup_threshold = dup_threshold

    def search(self, query: str | list[str], k: int = 8, filters: Filters = Filters(), max_per_doc: int = 4,
               mode: str = "hybrid", dedupe: bool = True) -> list[Hit]:
        variants = [query] if isinstance(query, str) else query
        fused: dict[int, float] = {}
        best: dict[int, dict[str, int]] = {}
        for v in variants:
            lists: dict[str, list[int]] = {}
            if mode in ("hybrid", "bm25"):
                lists["bm25"] = [cid for cid, _ in self.store.bm25_search(v, self.pool, filters)]
            if mode in ("hybrid", "dense"):
                q = self.embedder.embed([v], "query")[0]
                lists["dense"] = [cid for cid, _ in self.store.dense_search(q, self.pool, self.embedder.name, filters)]
            for ranker, ids in lists.items():
                for r, cid in enumerate(ids, start=1):
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + r)
                    prev = best.setdefault(cid, {}).get(ranker)
                    best[cid][ranker] = r if prev is None else min(prev, r)
        order = sorted(fused, key=lambda c: -fused[c])[: self.pool * 2]
        chunks = self.store.get_chunks(order)
        hits: list[Hit] = []
        kept: list[tuple[set[int], int]] = []  # (shingles, index into hits)
        per_doc: dict[str, int] = {}
        for cid in order:
            c = chunks.get(cid)
            if c is None:
                continue
            if dedupe:
                sh = shingles(c.text)
                dup = next((j for s, j in kept if jaccard(sh, s) >= self.dup_threshold), None)
                if dup is not None:
                    # Same passage in an older/newer filing: keep the most recent copy at the better rank.
                    if c.filed > hits[dup].chunk.filed and per_doc.get(c.doc_id, 0) < max_per_doc:
                        old = hits[dup]
                        per_doc[old.chunk.doc_id] -= 1
                        per_doc[c.doc_id] = per_doc.get(c.doc_id, 0) + 1
                        hits[dup] = Hit(c, old.score, old.bm25_rank, old.dense_rank)
                    continue
            if per_doc.get(c.doc_id, 0) >= max_per_doc:
                continue
            per_doc[c.doc_id] = per_doc.get(c.doc_id, 0) + 1
            hits.append(Hit(c, fused[cid], best[cid].get("bm25"), best[cid].get("dense")))
            if dedupe:
                kept.append((shingles(c.text), len(hits) - 1))
            if len(hits) >= k:
                break
        return hits
