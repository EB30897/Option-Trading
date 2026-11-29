"""
Retrieval evaluation: is the passage that answers the question actually retrieved?

An eval case names the question, optional filters, and what a correct hit looks like:
a section substring (e.g. "Item 1A") and/or phrases that must appear in the chunk.
Reported per retrieval mode (bm25 / dense / hybrid) so you can see what each ranker
contributes:

* recall@k - fraction of questions with at least one correct chunk in the top k
* MRR      - mean reciprocal rank of the first correct chunk (1.0 = always first)

Answer quality is checked separately: ``verify_citations`` confirms each quote is in
the chunk it cites.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from rag.query import SynonymExpander
from rag.retrieve import Hit, Retriever
from rag.store import Filters


@dataclass(frozen=True)
class EvalCase:
    question: str
    ticker: str | None = None
    section_contains: str | None = None
    text_contains: tuple[str, ...] = field(default_factory=tuple)  # all must appear
    text_any: tuple[str, ...] = field(default_factory=tuple)  # at least one must appear

    def matches(self, h: Hit) -> bool:
        if self.section_contains and self.section_contains.lower() not in h.chunk.section.lower():
            return False
        text = h.chunk.text.lower()
        if self.text_any and not any(p.lower() in text for p in self.text_any):
            return False
        return all(p.lower() in text for p in self.text_contains)


def load_cases(path: Path) -> list[EvalCase]:
    raw = json.loads(path.read_text())
    return [EvalCase(c["question"], c.get("ticker"), c.get("section_contains"), tuple(c.get("text_contains", [])),
                     tuple(c.get("text_any", []))) for c in raw]


def evaluate(retriever: Retriever, cases: list[EvalCase], k: int = 5,
             modes: tuple[str, ...] = ("bm25", "dense", "hybrid"), expander: SynonymExpander | None = None,
             dedupe: bool = True) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for mode in modes:
        found, rr, misses = 0, 0.0, []
        for case in cases:
            query = expander.variants(case.question) if expander else case.question
            hits = retriever.search(query, k=k, filters=Filters(ticker=case.ticker), mode=mode, dedupe=dedupe)
            rank = next((i for i, h in enumerate(hits, start=1) if case.matches(h)), None)
            if rank is None:
                misses.append(case.question)
            else:
                found += 1
                rr += 1.0 / rank
        n = max(len(cases), 1)
        out[mode] = {f"recall@{k}": round(found / n, 3), "mrr": round(rr / n, 3), "n": len(cases), "misses": misses}
    return out
