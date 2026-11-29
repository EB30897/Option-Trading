"""
Agent 6 - Filings: material corporate events from SEC EDGAR, plus an optional cited brief.

8-K item codes are a structured, free and authoritative event feed. A company has to
file within four business days of, for example, a restatement (4.02), a bankruptcy
(1.03), a delisting notice (3.01), a material cybersecurity incident (1.05) or an
auditor change (4.01). These are binary gap risks that no volatility model prices,
so they go to the Risk Manager as red (veto) or amber (size haircut) flags.

The optional ``brief`` asks the RAG index a fixed question about the ticker's most
recent filings and attaches the cited answer to the report for the audit trail.
"""

from __future__ import annotations

from datetime import date, timedelta
from collections.abc import Awaitable, Callable
from typing import Literal, Protocol

from agents.base import BaseAgent
from config.settings import Settings
from core import clock
from core.schemas import AgentMeta, AgentStatus, CommitteeState, FilingEvent, FilingsReport
from rag.edgar import ITEM_8K, Filing

BRIEF_QUESTION = ("What material risks, legal or regulatory proceedings, guidance changes, or unusual events "
                  "were disclosed in these recent filings?")


class FilingsSource(Protocol):
    async def filings(self, ticker: str, forms: tuple[str, ...] = ..., limit_per_form: int = ...,
                      since: date | None = ...) -> list[Filing]: ...


def classify(f: Filing) -> FilingEvent:
    descs = [ITEM_8K.get(i, ("Unknown item", "info"))[0] for i in f.items]
    sev = [ITEM_8K.get(i, ("", "info"))[1] for i in f.items]
    severity: Literal["red", "amber", "info"] = "red" if "red" in sev else "amber" if "amber" in sev else "info"
    return FilingEvent(form=f.form, filed=f.filed, items=list(f.items), descriptions=descs,
                       severity=severity, url=f.url)


class FilingsAgent(BaseAgent[FilingsReport]):
    name = "filings"

    def __init__(self, settings: Settings, source: FilingsSource, briefer: "Briefer | None" = None) -> None:
        super().__init__(settings)
        self.source = source
        self.briefer = briefer

    async def _run(self, state: CommitteeState, ticker: str, meta: AgentMeta) -> FilingsReport:
        cfg = self.settings.filings
        since = clock.today() - timedelta(days=cfg.lookback_days)
        filings = await self.source.filings(ticker, forms=("8-K",), limit_per_form=50, since=since)
        events = [classify(f) for f in filings]
        red: list[str] = []
        amber: list[str] = []
        for e in events:
            for item, desc in zip(e.items, e.descriptions):
                sev = ITEM_8K.get(item, ("", "info"))[1]
                label = f"{item} {desc} ({e.filed})"
                (red if sev == "red" else amber if sev == "amber" else []).append(label)
        meta.reasoning.append(f"{len(events)} 8-K filings in the last {cfg.lookback_days} days; "
                              f"red: {red or 'none'}; amber: {amber or 'none'}")
        brief: str | None = None
        sources: list[str] = []
        if cfg.brief and self.briefer is not None:
            try:
                brief, sources = await self.briefer(ticker)
            except Exception as exc:  # noqa: BLE001 - the brief is informational only
                meta.status = AgentStatus.DEGRADED
                meta.reasoning.append(f"brief unavailable: {exc!r}")
        return FilingsReport(meta=meta, ticker=ticker, lookback_days=cfg.lookback_days, events=events,
                             red_flags=red, amber_flags=amber, brief=brief, brief_sources=sources)

    def fallback(self, ticker: str, meta: AgentMeta) -> FilingsReport:
        return FilingsReport(meta=meta, ticker=ticker, lookback_days=self.settings.filings.lookback_days, events=[],
                             red_flags=[], amber_flags=[])


Briefer = Callable[[str], Awaitable[tuple[str | None, list[str]]]]


def make_rag_briefer(settings: Settings) -> Briefer:
    """Brief built from the RAG index (cited Claude answer if a key is set, else extractive)."""
    import os

    from rag.answer import Answerer
    from rag.embed import build_embedder
    from rag.query import SynonymExpander
    from rag.retrieve import Retriever
    from rag.store import Filters, RagStore

    store = RagStore(settings.rag.store_path)
    retriever = Retriever(store, build_embedder(settings.rag.embedder, settings.rag.embed_model))
    answerer = Answerer(settings.rag.model, settings.rag.effort,
                        use_llm=settings.rag.llm and bool(os.environ.get("ANTHROPIC_API_KEY")))
    since = (clock.today() - timedelta(days=120)).isoformat()

    async def brief(ticker: str) -> tuple[str | None, list[str]]:
        hits = retriever.search(SynonymExpander().variants(BRIEF_QUESTION), k=8, filters=Filters(ticker=ticker, since=since))
        if not hits:
            return None, []
        ans = await answerer.answer(BRIEF_QUESTION, hits)
        return ans.text, sorted({c.source for c in ans.citations})

    return brief
