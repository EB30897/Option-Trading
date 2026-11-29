"""RAG pipeline on small fictional fixture filings (offline; the LLM is stubbed)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rag.answer import Answerer, extractive_answer, parse_cited_response, search_result_blocks, verify_citations
from rag.chunking import chunk_document, html_to_lines, split_sections
from rag.embed import HashingEmbedder
from rag.evaluate import evaluate, load_cases
from rag.ingest import ingest_file
from rag.query import SynonymExpander
from rag.retrieve import Retriever, jaccard, shingles
from rag.store import Filters, RagStore, fts_query

DATA = Path(__file__).parent / "data" / "rag"


@pytest.fixture
def retriever(tmp_path: Path) -> Retriever:
    store = RagStore(tmp_path / "rag.db")
    emb = HashingEmbedder()
    assert ingest_file(store, emb, DATA / "acme_10k.htm", ticker="ACME", form="10-K", filed="2026-02-01") > 0
    assert ingest_file(store, emb, DATA / "globex_8k.htm", ticker="GLBX", form="8-K", filed="2026-11-22") > 0
    return Retriever(store, emb)


def test_html_cleaning_drops_hidden_xbrl_and_scripts() -> None:
    lines = html_to_lines((DATA / "acme_10k.htm").read_text())
    assert not any("hidden xbrl" in ln for ln in lines)
    assert any(ln.startswith("Item 1A. Risk Factors") for ln in lines)


def test_sections_follow_items_skip_toc_and_ignore_hash_table_rows() -> None:
    lines = html_to_lines((DATA / "acme_10k.htm").read_text())
    paths = [s.path for s in split_sections(lines, "10-K")]
    assert "Part I > Item 1A. Risk Factors > Supply Chain Risks" in paths
    assert "Part I > Item 3. Legal Proceedings" in paths
    assert not any("# 1" in p for p in paths)  # an HTML table row starting with '#' is not a heading
    chunks = chunk_document((DATA / "globex_8k.htm").read_text(), "GLBX 8-K", form="8-K")
    assert {c.section.split(".")[0] for c in chunks} >= {"Item 4", "Item 5"}
    assert all(c.header.startswith("GLBX 8-K > ") for c in chunks)


def test_long_paragraphs_split_on_sentences() -> None:
    text = "# Notes\n" + " ".join(f"Sentence number {i} talks about widgets and margins." for i in range(200))
    chunks = chunk_document(text, "X doc", is_html=False, max_words=120)
    assert len(chunks) > 5 and max(c.n_words for c in chunks) <= 140


def test_fts_query_is_safe() -> None:
    assert fts_query('What is "Acme"\'s risk?; DROP TABLE') == '"acme" OR "risk" OR "drop" OR "table"'


def test_hybrid_retrieval_with_filters(retriever: Retriever) -> None:
    hits = retriever.search("class action lawsuit shareholders", k=3, filters=Filters(ticker="ACME"))
    assert hits and "Legal Proceedings" in hits[0].chunk.section
    assert all(h.chunk.ticker == "ACME" for h in hits)
    assert retriever.search("restatement revenue recognition", k=3, filters=Filters(ticker="ACME", forms=("8-K",))) == []


def test_synonym_expansion_bridges_vocabulary_gap(retriever: Retriever) -> None:
    q = "How much stock did Acme buy back?"
    variants = SynonymExpander().variants(q)
    assert len(variants) == 2 and "repurchase" in variants[1]
    hits = retriever.search(variants, k=2, filters=Filters(ticker="ACME"))
    assert any("repurchased $350 million" in h.chunk.text for h in hits)


def test_near_duplicates_are_collapsed_to_newest(tmp_path: Path) -> None:
    store, emb = RagStore(tmp_path / "d.db"), HashingEmbedder()
    para = "# Risks\n" + "The Company relies on a single supplier in Vietnam for all final assembly of widgets. " * 6
    for year in ("2025", "2026"):
        p = tmp_path / f"acme_{year}.md"
        p.write_text(para)
        ingest_file(store, emb, p, ticker="ACME", form="10-K", filed=f"{year}-02-01")
    r = Retriever(store, emb)
    assert len(r.search("single supplier Vietnam", k=5, dedupe=False)) == 2
    hits = r.search("single supplier Vietnam", k=5)
    assert len(hits) == 1 and hits[0].chunk.filed == "2026-02-01"
    assert jaccard(shingles("a b c d e f"), shingles("a b c d e f")) == 1.0


def test_retrieval_eval_harness(retriever: Retriever) -> None:
    res = evaluate(retriever, load_cases(DATA / "eval.json"), k=3, expander=SynonymExpander())
    assert res["hybrid"]["recall@3"] >= 0.8, res["hybrid"]
    assert set(res) == {"bm25", "dense", "hybrid"}


def test_extractive_answer_is_cited_and_verifiable(retriever: Retriever) -> None:
    q = "Why must Globex restate its financial statements?"
    hits = retriever.search(q, k=4, filters=Filters(ticker="GLBX"))
    ans = extractive_answer(q, hits)
    assert ans.citations and "[1]" in ans.text
    assert verify_citations(ans) == []
    assert "No relevant passages" in extractive_answer(q, []).text


class _Block(SimpleNamespace):
    pass


def test_llm_answer_maps_search_result_citations(retriever: Retriever) -> None:
    q = "Why must Globex restate?"
    hits = retriever.search(q, k=3, filters=Filters(ticker="GLBX"))
    target = next(i for i, h in enumerate(hits) if "4.02" in h.chunk.section)
    quote = "errors in revenue recognition for multi-year licensing contracts"
    seen: dict[str, Any] = {}

    async def create(**kw: Any) -> SimpleNamespace:
        seen.update(kw)
        cite = SimpleNamespace(type="search_result_location", search_result_index=target, cited_text=quote,
                               source="u", title="t", start_block_index=0, end_block_index=1)
        return SimpleNamespace(stop_reason="end_turn", model="claude-opus-5-5", content=[
            _Block(type="text", text="Globex will restate because of ", citations=None),
            _Block(type="text", text="revenue-recognition errors on licensing contracts", citations=[cite]),
            _Block(type="text", text=".", citations=None)])

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    ans = asyncio.run(Answerer(client=client).answer(q, hits))
    assert ans.mode == "llm" and ans.text.startswith("Globex will restate") and "[1]" in ans.text
    assert ans.citations[0].chunk_id == hits[target].chunk.chunk_id and verify_citations(ans) == []
    blocks = seen["messages"][0]["content"]
    assert blocks[0]["type"] == "search_result" and blocks[0]["citations"] == {"enabled": True}
    assert "format" not in seen["output_config"]  # citations can't be combined with structured outputs
    # A fabricated quote is caught by verification
    bad = parse_cited_response([_Block(type="text", text="x", citations=[SimpleNamespace(
        type="search_result_location", search_result_index=target, cited_text="made up words")])], hits)
    ans.citations = bad[1]
    assert verify_citations(ans)


def test_refusal_or_error_falls_back_to_extractive(retriever: Retriever) -> None:
    hits = retriever.search("CFO resigned", k=3, filters=Filters(ticker="GLBX"))

    async def refuse(**kw: Any) -> SimpleNamespace:
        return SimpleNamespace(stop_reason="refusal", content=[])

    async def boom(**kw: Any) -> SimpleNamespace:
        raise ConnectionError("down")

    for fn in (refuse, boom):
        client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=fn)))
        ans = asyncio.run(Answerer(client=client).answer("Did the CFO resign?", hits))
        assert ans.mode == "extractive" and ans.note
    assert search_result_blocks(hits)[0]["source"]
