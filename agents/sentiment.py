"""Agent 2 - News & Sentiment: polarity, catalyst class, freshness decay, macro risk."""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone

from agents.base import BaseAgent
from config.settings import Settings
from core.schemas import (
    AgentMeta,
    AgentStatus,
    CatalystType,
    CommitteeState,
    MacroEvent,
    NewsItem,
    ScoredHeadline,
    SentimentReport,
)
from data_feeds.base import MacroCalendarProvider, NewsProvider
from llm.claude import HeadlineClassifier

# (pattern, catalyst, impact). First match wins, so order specific -> generic.
_CATALYST_RULES: list[tuple[re.Pattern[str], CatalystType, float]] = [
    (re.compile(r"\b(guidance|outlook|forecast)\b", re.I), CatalystType.GUIDANCE, 0.85),
    (re.compile(r"\b(beats?|miss(es)?|earnings|quarterly results|eps)\b", re.I), CatalystType.EARNINGS, 0.80),
    (re.compile(r"\b(lawsuit|sues?|antitrust|probe|investigation|regulator|fine[sd]?|recall)\b", re.I),
     CatalystType.LEGAL_REGULATORY, 0.75),
    (re.compile(r"\b(acquire[sd]?|acquisition|merger|takeover|buyout)\b", re.I), CatalystType.M_AND_A, 0.80),
    (re.compile(r"\b(upgrade[sd]?|downgrade[sd]?|price target|initiates? coverage)\b", re.I),
     CatalystType.ANALYST_REVISION, 0.55),
    (re.compile(r"\b(launch(es|ed)?|unveil[sd]?|introduces?|new product)\b", re.I), CatalystType.PRODUCT_LAUNCH, 0.45),
    (re.compile(r"\b(buyback|repurchase|dividend)\b", re.I), CatalystType.CAPITAL_RETURN, 0.40),
    (re.compile(r"\b(ceo|cfo|resigns?|steps down|appoint(s|ed)?|names new)\b", re.I), CatalystType.MANAGEMENT, 0.35),
    (re.compile(r"\b(10-[KQ]|8-K|13[DG]|S-1|form 4|files)\b", re.I), CatalystType.SEC_FILING, 0.25),
    (re.compile(r"\b(fed|fomc|cpi|inflation|tariffs?|recession|rate (hike|cut))\b", re.I),
     CatalystType.MACRO_SHOCK, 0.60),
]

_POS = {
    "beat", "beats", "upgrade", "upgrades", "upgraded", "raises", "raised", "record", "strong", "robust",
    "accelerates", "surge", "surges", "buyback", "outperform", "growth", "approval", "approved", "wins",
    "increase", "demand", "expands", "partnership", "breakthrough",
}
_NEG = {
    "miss", "misses", "downgrade", "downgrades", "downgraded", "cuts", "cut", "lawsuit", "antitrust",
    "probe", "recall", "recalls", "weak", "weaker", "slowing", "decline", "falls", "plunge", "investigation",
    "sell", "underperform", "fraud", "delay", "delays", "concerns", "layoffs", "warning",
}
_NEGATORS = {"not", "no", "without", "fails", "failed"}
_WORD = re.compile(r"[a-z0-9\-]+")


def lexicon_polarity(text: str) -> float:
    """Bag-of-words polarity in [-1, 1] with one-token negation flipping."""
    tokens = _WORD.findall(text.lower())
    score = 0.0
    for i, tok in enumerate(tokens):
        s = 1.0 if tok in _POS else -1.0 if tok in _NEG else 0.0
        if s and i > 0 and tokens[i - 1] in _NEGATORS:
            s = -s
        score += s
    return float(math.tanh(score / 1.5))


def classify_catalyst(text: str) -> tuple[CatalystType, float]:
    for pattern, cat, impact in _CATALYST_RULES:
        if pattern.search(text):
            return cat, impact
    return CatalystType.OTHER, 0.2


def freshness(published_at: datetime, now: datetime, half_life_hours: float) -> float:
    age_h = max((now - published_at).total_seconds() / 3600.0, 0.0)
    return float(0.5 ** (age_h / half_life_hours))


class NewsSentimentAgent(BaseAgent[SentimentReport]):
    name = "news_sentiment"

    def __init__(
        self,
        settings: Settings,
        news: NewsProvider,
        macro: MacroCalendarProvider,
        llm: HeadlineClassifier | None = None,
    ) -> None:
        super().__init__(settings)
        self.news = news
        self.macro = macro
        self.llm = llm

    async def _run(self, state: CommitteeState, ticker: str, meta: AgentMeta) -> SentimentReport:
        cfg = self.settings.sentiment
        now = datetime.now(timezone.utc)
        items = await self.news.get_news(ticker, since=now - timedelta(hours=cfg.lookback_hours))
        horizon = now + timedelta(days=self.settings.quant.dte_max)
        macro_events = await self.macro.get_events(now, horizon)
        scored = await self._score(ticker, items, now, meta)
        return self._aggregate(ticker, scored, macro_events, now, meta)

    async def _score(
        self, ticker: str, items: list[NewsItem], now: datetime, meta: AgentMeta
    ) -> list[ScoredHeadline]:
        cfg = self.settings.sentiment
        llm_labels: dict[str, tuple[CatalystType, float, float]] = {}
        if self.llm is not None and items:
            try:
                llm_labels = await self.llm.classify(ticker, items[: self.settings.llm.max_headlines])
                meta.reasoning.append(f"LLM classified {len(llm_labels)}/{len(items)} headlines")
            except Exception as exc:  # noqa: BLE001 - fall back to lexicon
                meta.status = AgentStatus.DEGRADED
                meta.reasoning.append(f"LLM classifier unavailable ({type(exc).__name__}); lexicon fallback")

        out = []
        for it in items:
            text = f"{it.headline}. {it.summary}"
            if it.id in llm_labels:
                cat, impact, pol = llm_labels[it.id]
                source = "llm"
            else:
                cat, impact = classify_catalyst(text)
                pol = lexicon_polarity(text)
                source = "lexicon"
            out.append(
                ScoredHeadline(
                    news_id=it.id, headline=it.headline, source=it.source, published_at=it.published_at,
                    catalyst=cat, polarity=round(pol, 4), impact=impact,
                    freshness_weight=round(freshness(it.published_at, now, cfg.half_life_hours), 4),
                    classifier=source,
                )
            )
        return sorted(out, key=lambda h: h.published_at, reverse=True)

    def _aggregate(
        self,
        ticker: str,
        scored: list[ScoredHeadline],
        macro_events: list[MacroEvent],
        now: datetime,
        meta: AgentMeta,
    ) -> SentimentReport:
        cfg = self.settings.sentiment
        sw = cfg.source_weights
        weights = [h.freshness_weight * h.impact * sw.get(h.source, sw.get("default", 1.0)) for h in scored]
        total_w = sum(weights)
        polarity = sum(w * h.polarity for w, h in zip(weights, scored)) / total_w if total_w > 0 else 0.0

        material = [h for h in scored if abs(h.polarity) > 0.1]
        max_fresh = max((h.freshness_weight for h in material), default=0.0)
        # Probabilistic-OR confidence: several fresh, impactful headlines => near 1.
        confidence = 1.0 - math.prod(1.0 - h.freshness_weight * h.impact for h in material)
        effective = max(-1.0, min(1.0, polarity * confidence))
        stale = max_fresh < cfg.min_actionable_freshness
        if stale:
            effective = 0.0

        dominant = None
        if material:
            top = max(material, key=lambda h: h.freshness_weight * h.impact * abs(h.polarity))
            dominant = top.catalyst
            meta.reasoning.append(
                f"dominant catalyst {top.catalyst.value}: '{top.headline}' "
                f"(pol {top.polarity:+.2f}, fresh {top.freshness_weight:.2f})"
            )
        near = now + timedelta(days=cfg.macro_window_days)
        macro_flag = any(e.importance == "high" and e.scheduled_at <= near for e in macro_events)
        meta.reasoning.append(
            f"{len(scored)} headlines, polarity {polarity:+.3f} x confidence {confidence:.2f} "
            f"= signal {effective:+.3f}{' (STALE)' if stale else ''}; "
            f"{len(macro_events)} macro events before max expiry"
            + ("; HIGH-IMPACT MACRO EVENT IMMINENT" if macro_flag else "")
        )
        return SentimentReport(
            meta=meta, ticker=ticker, polarity=round(polarity, 4), freshness_weight=round(max_fresh, 4),
            effective_signal=round(effective, 4), dominant_catalyst=dominant, headlines=scored,
            macro_events_in_window=macro_events, macro_risk_flag=macro_flag, stale=stale,
        )

    def fallback(self, ticker: str, meta: AgentMeta) -> SentimentReport:
        return SentimentReport(
            meta=meta, ticker=ticker, polarity=0.0, freshness_weight=0.0, effective_signal=0.0,
            dominant_catalyst=None, headlines=[], macro_events_in_window=[], macro_risk_flag=True, stale=True,
        )
