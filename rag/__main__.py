"""
RAG CLI.

    python -m rag ingest --tickers AAPL MSFT --forms 10-K 10-Q 8-K --limit 2
    python -m rag ingest-file notes/research.md --ticker AAPL
    python -m rag ask "What are Apple's main supply-chain risks?" --ticker AAPL [--no-llm] [--show-chunks]
    python -m rag eval --cases rag_eval.json [--k 5]
    python -m rag reindex        # (re)embed chunks with the configured embedder
    python -m rag stats
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from config.settings import Settings, load_settings
from rag.answer import Answerer, verify_citations
from rag.edgar import EdgarClient
from rag.embed import build_embedder
from rag.evaluate import evaluate, load_cases
from rag.ingest import ingest_edgar, ingest_file, reindex
from rag.retrieve import Retriever
from rag.store import Filters, RagStore

ROOT = Path(__file__).resolve().parents[1]


def _open(settings: Settings) -> tuple[RagStore, Retriever]:
    store = RagStore(settings.rag.store_path)
    return store, Retriever(store, build_embedder(settings.rag.embedder, settings.rag.embed_model))


async def _run(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    store, retriever = _open(settings)
    try:
        if args.cmd == "ingest":
            async with EdgarClient() as edgar:
                res = await ingest_edgar(store, retriever.embedder, edgar, args.tickers or settings.watchlist,
                                         tuple(args.forms), args.limit)
            print(json.dumps({"new_chunks": res, **store.stats()}, indent=2))
        elif args.cmd == "ingest-file":
            n = ingest_file(store, retriever.embedder, Path(args.path), ticker=(args.ticker or "").upper(), form=args.form)
            print(f"ingested {n} chunks from {args.path}")
        elif args.cmd == "reindex":
            print(f"embedded {reindex(store, retriever.embedder)} chunks with {retriever.embedder.name}")
        elif args.cmd == "stats":
            print(json.dumps(store.stats(), indent=2))
        elif args.cmd == "eval":
            print(json.dumps(evaluate(retriever, load_cases(Path(args.cases)), k=args.k), indent=2))
        elif args.cmd == "ask":
            hits = retriever.search(args.question, k=args.k,
                                    filters=Filters(ticker=args.ticker, forms=tuple(args.forms) if args.forms else None))
            use_llm = settings.rag.llm and not args.no_llm and bool(os.environ.get("ANTHROPIC_API_KEY"))
            ans = await Answerer(settings.rag.model, settings.rag.effort, use_llm=use_llm).answer(args.question, hits)
            print(ans.render())
            problems = verify_citations(ans)
            if problems:
                print("CITATION CHECK FAILED:", problems, file=sys.stderr)
            if args.show_chunks:
                for i, h in enumerate(hits, 1):
                    print(f"\n--- #{i} rrf={h.score:.4f} bm25={h.bm25_rank} dense={h.dense_rank} | {h.chunk.header}")
                    print(h.chunk.text[:700])
    finally:
        store.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m rag")
    p.add_argument("--config", type=Path, default=ROOT / "config" / "config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ingest")
    i.add_argument("--tickers", nargs="+", type=str.upper)
    i.add_argument("--forms", nargs="+", default=["10-K", "10-Q", "8-K"])
    i.add_argument("--limit", type=int, default=2, help="most recent N filings per form")
    f = sub.add_parser("ingest-file")
    f.add_argument("path")
    f.add_argument("--ticker")
    f.add_argument("--form", default="doc")
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--ticker", type=str.upper)
    a.add_argument("--forms", nargs="+")
    a.add_argument("--k", type=int, default=8)
    a.add_argument("--no-llm", action="store_true")
    a.add_argument("--show-chunks", action="store_true")
    e = sub.add_parser("eval")
    e.add_argument("--cases", required=True)
    e.add_argument("--k", type=int, default=5)
    sub.add_parser("reindex")
    sub.add_parser("stats")
    return asyncio.run(_run(p.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
