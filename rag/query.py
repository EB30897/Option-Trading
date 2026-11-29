"""
Query expansion for the vocabulary gap between how people ask and how filings are written.

Analysts ask "did they buy back stock?"; the 10-K says "the Company repurchased $85.8
billion of its common stock". Lexical retrieval (and the offline hashing embedder)
can't bridge that on its own. Two levers, fused with RRF across query variants:

* ``SynonymExpander`` - deterministic map from plain-English phrasing to filing
  vocabulary. Free and predictable; extend it for your domain.
* ``LLMRewriter`` - Claude rewrites the question into 3 phrasings in SEC-filing
  language (structured output). Better coverage, costs a small request per query.
"""

from __future__ import annotations

import json
import re
from typing import Any

# plain phrasing -> filing vocabulary (added as an extra query variant, never replacing the original)
FINANCE_SYNONYMS: dict[str, str] = {
    r"\bbuy(s|ing)?[- ]?backs?\b|\bbought back\b|\bbuy back\b": "repurchase repurchased share repurchase program",
    r"\bsole (supplier|source)s?\b|\bsingle supplier\b|\bone supplier\b": "single-source only one source limited number of suppliers",
    r"\blawsuits?\b|\bsued\b|\bcourt cases?\b": "litigation legal proceedings complaint",
    r"\bset(ting)? aside money\b|\bput aside\b|\breserves? for\b": "reserves accrual provision",
    r"\blay[- ]?offs?\b|\bjob cuts\b|\bheadcount\b": "workforce reduction restructuring severance",
    r"\btrade restrictions?\b|\bexport (rules|limits|bans?)\b|\bshipping chips abroad\b": "export controls export control laws licenses sanctions tariffs",
    r"\bchips?\b": "semiconductors GPUs products",
    r"\bcontract manufactur\w*\b|\bwho makes\b|\bmanufactured by\b": "outsourcing partners manufacturing partners assembly",
    r"\bcapital ratio\b|\btier 1\b": "CET1 common equity tier 1 capital ratio",
    r"\bprofit margins?\b|\bmargins?\b": "gross margin",
    r"\bhackers?\b|\bcyber ?attacks?\b|\bdata breach\w*\b": "cybersecurity incident security breach",
    r"\bcompetition (rules|law)\b|\bantitrust\b": "antitrust competition law Digital Markets Act investigation",
    r"\bwrite[- ]?downs?\b|\bwrote down\b|\bcharges? on inventory\b|\binventory charge\b": "impairment excess inventory charge purchase obligations",
    r"\bbiggest customers?\b|\blargest customers?\b|\bcustomer concentration\b": "direct customers indirect customers percentage of revenue",
    r"\bpay(out)?s? to shareholders\b|\bdividends? per share\b": "cash dividends declared per share",
    r"\binterest (income|earnings)\b": "net interest income NII",
    r"\bauditor\b": "independent registered public accounting firm",
    r"\bguidance\b|\boutlook\b": "outlook expects anticipates forward-looking",
}


class SynonymExpander:
    def __init__(self, mapping: dict[str, str] | None = None) -> None:
        self.rules = [(re.compile(p, re.I), rep) for p, rep in (mapping or FINANCE_SYNONYMS).items()]

    def variants(self, query: str) -> list[str]:
        extra = [rep for pat, rep in self.rules if pat.search(query)]
        return [query, f"{query} {' '.join(extra)}"] if extra else [query]


_REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"rewrites": {"type": "array", "items": {"type": "string"}}},
    "required": ["rewrites"],
    "additionalProperties": False,
}


class LLMRewriter:
    """Claude rewrites a question into the vocabulary SEC filings actually use."""

    def __init__(self, model: str = "claude-opus-5-5", client: Any = None, n: int = 3) -> None:
        self.model = model
        self.n = n
        if client is None:
            import anthropic

            client = anthropic.AsyncAnthropic(max_retries=2, timeout=60)
        self.client = client

    async def variants(self, query: str) -> list[str]:
        resp = await self.client.beta.messages.create(
            model=self.model, max_tokens=2000,
            system=("Rewrite the user's question into search queries phrased the way US SEC filings (10-K, 10-Q, "
                    "8-K) would state the answer: formal disclosure vocabulary, likely section names, key terms. "
                    f"Return exactly {self.n} rewrites."),
            messages=[{"role": "user", "content": query}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": _REWRITE_SCHEMA}},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        if resp.stop_reason in ("refusal", "max_tokens"):
            return [query]
        text = next((getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text"), "{}")
        rewrites = [r for r in json.loads(text).get("rewrites", []) if isinstance(r, str) and r.strip()]
        return [query, *rewrites[: self.n]]
