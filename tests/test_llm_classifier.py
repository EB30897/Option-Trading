"""The LLM layer is optional; these tests stub the API client (no network, no key, no cost)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agents.sentiment import NewsSentimentAgent
from config.settings import LLMCfg, load_settings
from core.schemas import AccountState, CatalystType, CommitteeState, NewsItem
from data_feeds.base import NewsProvider, StaticMacroCalendar
from llm.claude import HeadlineClassifier, InMemoryLabelCache
from storage.audit import AuditStore

NOW = datetime.now(timezone.utc)
CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"


def item(i: str, headline: str, ticker: str = "MSFT") -> NewsItem:
    return NewsItem(id=i, ticker=ticker, headline=headline, published_at=NOW)


class StubClient:
    """Answers every request by labelling each headline it was sent."""

    def __init__(self, stop_reason: str = "end_turn", polarity: float = -1.7) -> None:
        self.calls: list[dict[str, Any]] = []
        self.stop_reason = stop_reason
        self.polarity = polarity
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    async def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        sent = json.loads(kwargs["messages"][0]["content"].split("\n", 1)[1])
        labels = [{"news_id": h["news_id"], "catalyst": "legal_regulatory", "polarity": self.polarity, "impact": 0.8}
                  for h in sent] + [{"news_id": "bogus", "catalyst": "other", "polarity": 1.0, "impact": 1.0}]
        return SimpleNamespace(stop_reason=self.stop_reason,
                               usage=SimpleNamespace(input_tokens=1_000, output_tokens=200),
                               content=[SimpleNamespace(type="text", text=json.dumps({"labels": labels}))])


def cfg(**kw: Any) -> LLMCfg:
    return LLMCfg(enabled=True, batch_window_s=0.01, **kw)


def test_parses_clips_drops_unknown_ids_and_records_cost() -> None:
    async def go() -> None:
        cache, client = InMemoryLabelCache(), StubClient()
        clf = HeadlineClassifier(cfg(), cache=cache, client=client)
        res = await clf.classify("MSFT", [item("n1", "MSFT faces antitrust lawsuit"), item("n2", "MSFT files 10-Q")])
        assert res.labels["n1"] == (CatalystType.LEGAL_REGULATORY, 0.8, -1.0)  # polarity clipped
        assert set(res.labels) == {"n1", "n2"} and res.sent == 2
        call = client.calls[0]
        assert call["output_config"]["format"]["type"] == "json_schema" and call["model"] == "claude-opus-5-5"
        reqs, heads, cost = await cache.llm_usage_today()
        assert (reqs, heads) == (1, 2) and cost == pytest.approx(1_000 / 1e6 * 4.0 + 200 / 1e6 * 20.0)

    asyncio.run(go())


def test_cache_means_a_headline_is_never_paid_for_twice() -> None:
    async def go() -> None:
        client = StubClient()
        clf = HeadlineClassifier(cfg(), cache=InMemoryLabelCache(), client=client)
        await clf.classify("MSFT", [item("n1", "x")])
        res = await clf.classify("MSFT", [item("n1", "x")])
        assert len(client.calls) == 1 and res.cached == 1 and res.sent == 0

    asyncio.run(go())


def test_concurrent_tickers_are_batched_into_one_request() -> None:
    async def go() -> None:
        client = StubClient()
        clf = HeadlineClassifier(cfg(), cache=InMemoryLabelCache(), client=client)
        a, b = await asyncio.gather(clf.classify("MSFT", [item("m1", "x")]),
                                    clf.classify("AAPL", [item("a1", "y", "AAPL")]))
        assert len(client.calls) == 1
        assert set(a.labels) == {"m1"} and set(b.labels) == {"a1"}

    asyncio.run(go())


def test_daily_budget_falls_back_to_cache_only() -> None:
    async def go() -> None:
        client = StubClient()
        cache = InMemoryLabelCache()
        clf = HeadlineClassifier(cfg(max_requests_per_day=1), cache=cache, client=client)
        await clf.classify("MSFT", [item("n1", "x")])
        res = await clf.classify("MSFT", [item("n1", "x"), item("n2", "y")])
        assert len(client.calls) == 1 and set(res.labels) == {"n1"} and "budget" in res.note

    asyncio.run(go())


def test_refusal_raises_so_agent_falls_back() -> None:
    async def go() -> None:
        clf = HeadlineClassifier(cfg(), cache=InMemoryLabelCache(), client=StubClient(stop_reason="refusal"))
        with pytest.raises(RuntimeError, match="declined"):
            await clf.classify("MSFT", [item("n1", "x")])

    asyncio.run(go())


class _News(NewsProvider):
    def __init__(self, items: list[NewsItem]) -> None:
        self.items = items

    async def get_news(self, ticker: str, since: datetime) -> list[NewsItem]:
        return self.items


def test_ambiguous_only_mode_sends_only_uncertain_headlines(tmp_path: Path) -> None:
    async def go() -> None:
        s = load_settings(CONFIG)
        s.llm = cfg(mode="ambiguous_only")
        client = StubClient(polarity=0.4)
        audit = AuditStore(tmp_path / "a.db")  # also exercises the SQLite label cache
        clf = HeadlineClassifier(s.llm, cache=audit, client=client)
        news = [item("clear", "Analyst downgrades MSFT to Sell, cuts price target"),
                item("vague", "MSFT to host event in Seattle next week")]
        agent = NewsSentimentAgent(s, _News(news), StaticMacroCalendar([]), clf)
        state = CommitteeState(watchlist=["MSFT"], account=AccountState(equity=1, start_of_day_equity=1, cash=1,
                                                                        buying_power=1))
        rep = await agent.run(state, "MSFT")
        sent = json.loads(client.calls[0]["messages"][0]["content"].split("\n", 1)[1])
        assert [h["news_id"] for h in sent] == ["vague"]
        by_id = {h.news_id: h for h in rep.headlines}
        assert by_id["vague"].classifier == "llm" and by_id["clear"].classifier == "lexicon"
        assert await audit.get_llm_labels(["vague"])  # persisted
        assert (await audit.llm_usage_today())[0] == 1
        audit.close()

    asyncio.run(go())
