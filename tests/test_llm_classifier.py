"""The LLM layer is optional; these tests stub the API client (no network, no key)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from config.settings import LLMCfg
from core.schemas import CatalystType, NewsItem
from llm.claude import HeadlineClassifier

ITEMS = [NewsItem(id="n1", ticker="MSFT", headline="MSFT faces antitrust lawsuit", published_at=datetime.now(timezone.utc)),
         NewsItem(id="n2", ticker="MSFT", headline="MSFT files 10-Q", published_at=datetime.now(timezone.utc))]


def _classifier(stop_reason: str, payload: dict[str, Any]) -> tuple[HeadlineClassifier, dict[str, Any]]:
    clf = HeadlineClassifier.__new__(HeadlineClassifier)
    clf.cfg = LLMCfg(enabled=True)
    seen: dict[str, Any] = {}

    async def create(**kwargs: Any) -> SimpleNamespace:
        seen.update(kwargs)
        return SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=json.dumps(payload))])

    clf.client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))  # type: ignore[assignment]
    return clf, seen


def test_parses_clips_and_drops_unknown_ids() -> None:
    clf, seen = _classifier("end_turn", {"labels": [
        {"news_id": "n1", "catalyst": "legal_regulatory", "polarity": -1.7, "impact": 0.8},
        {"news_id": "n2", "catalyst": "sec_filing", "polarity": 0.0, "impact": 0.2},
        {"news_id": "bogus", "catalyst": "other", "polarity": 1.0, "impact": 1.0},
    ]})
    out = asyncio.run(clf.classify("MSFT", ITEMS))
    assert out["n1"] == (CatalystType.LEGAL_REGULATORY, 0.8, -1.0)  # polarity clipped
    assert set(out) == {"n1", "n2"}
    assert seen["output_config"]["format"]["type"] == "json_schema"
    assert seen["model"] == "claude-opus-5-5"


def test_refusal_raises_so_agent_falls_back() -> None:
    clf, _ = _classifier("refusal", {"labels": []})
    with pytest.raises(RuntimeError, match="declined"):
        asyncio.run(clf.classify("MSFT", ITEMS))
