"""
Deterministic headline scoring: phrase rules first, then a bag-of-words fallback.

Phrase rules capture what single words get wrong ("cuts price target" is bearish even
though "price target" alone isn't; "did not miss" isn't bearish). Each matched span is
removed before word scoring so it isn't counted twice. Negators shortly before a
phrase or word flip its sign.

Measured on ``tests/data/headlines.tsv`` (see ``test_lexicon_benchmark``). That set
was written alongside these rules, so its accuracy is an in-sample regression check,
not an independent estimate. Validate on your own labelled news before relying on it.
"""

from __future__ import annotations

import math
import re

from core.schemas import CatalystType

_NEG_BEFORE = re.compile(r"\b(not|no|never|without|fails? to|failed to|didn'?t|did not|won'?t|unlikely to)\s+(\w+\s+){0,2}$", re.I)

_PHRASES: list[tuple[re.Pattern[str], float]] = [(re.compile(p, re.I), w) for p, w in [
    # --- results vs expectations
    (r"\b(beats?|beat|tops?|topped|exceeds?|exceeded|surpass(es|ed)?|crush(es|ed)?)\b[^.;]{0,40}?\b(estimates?|expectations|forecasts?|consensus|views?)\b", 2.0),
    (r"\b(miss(es|ed)?|falls? short of|fell short of|trails?|trailed|below)\b[^.;]{0,40}?\b(estimates?|expectations|forecasts?|consensus|views?)\b", -2.0),
    (r"\b(stronger|better)[- ]than[- ]expected\b", 1.5),
    (r"\b(weaker|worse|softer)[- ]than[- ]expected\b", -1.5),
    # --- guidance / targets / dividends
    (r"\b(raises?|raised|lifts?|lifted|boosts?|boosted|hikes?|hiked|ups|increases?|increased|reaffirms?)\b[^.;]{0,30}?\b(guidance|outlook|forecast|price target|target|dividend|payout)\b", 2.0),
    (r"\b(cuts?|lowers?|lowered|slash(es|ed)?|reduces?|reduced|trims?|trimmed|withdraws?|withdrew|suspends?|suspended|pulls?)\b[^.;]{0,30}?\b(guidance|outlook|forecast|price target|target|dividend|payout)\b", -2.0),
    (r"\b(price target|target)\b[^.;]{0,12}?\b(cut|lowered|reduced|slashed)\b", -2.0),
    (r"\b(price target|target)\b[^.;]{0,12}?\b(raised|lifted|boosted|hiked)\b", 2.0),
    # --- analyst ratings
    (r"\bupgrade[sd]?\b|\bupgrading\b|\bto (buy|outperform|overweight)\b", 1.5),
    (r"\bdowngrade[sd]?\b|\bdowngrading\b|\bto (sell|underperform|underweight)\b", -1.5),
    # --- price action
    (r"\b(shares?|stock)\b[^.;]{0,20}?\b(jumps?|jumped|soars?|soared|surges?|surged|rall(y|ies|ied)|climbs?|climbed|gains?|gained|rises?|rose|pops?|popped|spikes?)\b", 1.5),
    (r"\b(shares?|stock)\b[^.;]{0,20}?\b(falls?|fell|drops?|dropped|slides?|slid|plunges?|plunged|sinks?|sank|tumbles?|tumbled|slumps?|slumped|tanks?|tanked|declines?|declined|sheds?)\b", -1.5),
    (r"\b(record|all-time) (high|revenue|sales|profit|quarter|deliveries)\b", 1.5),
    # --- corporate events
    (r"\b(wins?|won|secures?|secured|awarded|lands?|landed|signs?|signed)\b[^.;]{0,30}?\b(contract|deal|order|approval|partnership)\b", 1.5),
    (r"\b(fda|regulatory|eu) (approval|approves|clears|nod)\b|\bapproves?\b[^.;]{0,20}?\b(drug|treatment|therapy|device)\b", 1.5),
    (r"\b(buyback|share repurchase|repurchase program)\b", 1.0),
    # Legal wins must come before the generic litigation rule (their span is then consumed).
    (r"\b(wins?|won|secures?|secured)\b[^.;]{0,15}?\b(dismissal|appeal|case|ruling|verdict)\b|\b(lawsuit|suit|case|charges) (dismissed|dropped|thrown out)\b", 2.5),
    (r"\b(lawsuit|sued|sues|antitrust|probe|investigation|subpoena|class action|indicted|charges filed)\b", -1.5),
    (r"\b(fined|fine of|penalty|penalt(y|ies) of)\b", -1.5),
    (r"\b(recall(s|ed)?|safety (concerns?|issue)|outage|breach|hack(ed)?)\b", -1.5),
    (r"\b(bankruptcy|chapter 11|default(s|ed)?|going concern|fraud|accounting irregularit(y|ies)|restatement)\b", -2.5),
    (r"\b(short[- ]seller|short report)\b", -1.5),
    (r"\b(layoffs?|job cuts|cuts? (\d[\d,]* )?jobs|workforce reduction)\b", -0.75),
    (r"\b(halts?|halted|delays?|delayed|postpones?|postponed|scraps?|scrapped|cancels?|cancell?ed)\b", -1.0),
    (r"\b(resigns?|resigned|ousted|steps down|stepped down|abrupt(ly)? (exit|departure))\b", -1.0),
    (r"\b(blocks?|blocked|rejects?|rejected|denies|denied)\b[^.;]{0,30}?\b(deal|merger|acquisition|approval|application)\b", -1.5),
    (r"\b(agrees? to (buy|acquire)|to be acquired|takeover (bid|offer)|buyout offer)\b", 0.75),
]]

_POS = {
    "beat", "beats", "record", "strong", "stronger", "robust", "accelerates", "accelerating", "surge", "surges",
    "outperform", "growth", "approval", "approved", "wins", "expands", "expansion", "partnership", "breakthrough",
    "upbeat", "optimistic", "bullish", "profit", "profitable", "rebound", "rebounds", "boom", "demand", "milestone",
}
_NEG = {
    "miss", "misses", "weak", "weaker", "slowing", "slowdown", "decline", "declines", "plunge", "loss", "losses",
    "underperform", "concerns", "warning", "warns", "bearish", "pessimistic", "downturn", "slump", "risk",
    "headwinds", "struggles", "glut", "shortfall", "disappointing", "disappoints", "crisis", "selloff",
}
_NEGATORS = {"not", "no", "without", "never", "fails", "failed"}
_WORD = re.compile(r"[a-z0-9\-']+")


def _negated(text: str, start: int) -> bool:
    return bool(_NEG_BEFORE.search(text[max(0, start - 30):start]))


def lexicon_score(text: str) -> float:
    """Raw signed score (unbounded). Positive = bullish."""
    score = 0.0
    remaining = text
    for pattern, weight in _PHRASES:
        for m in list(pattern.finditer(remaining)):
            score += -weight if _negated(remaining, m.start()) else weight
        remaining = pattern.sub(" ", remaining)
    tokens = _WORD.findall(remaining.lower())
    for i, tok in enumerate(tokens):
        s = 1.0 if tok in _POS else -1.0 if tok in _NEG else 0.0
        if s and any(t in _NEGATORS for t in tokens[max(0, i - 2):i]):
            s = -s
        score += 0.6 * s
    return score


def lexicon_polarity(text: str) -> float:
    """Polarity in [-1, 1]."""
    return float(math.tanh(lexicon_score(text) / 1.5))


# (pattern, catalyst, impact). First match wins: most specific first.
_CATALYST_RULES: list[tuple[re.Pattern[str], CatalystType, float]] = [(re.compile(p, re.I), c, i) for p, c, i in [
    # Results measured against expectations are earnings even when they mention analysts.
    (r"\b(beats?|tops?|topped|exceeds?|miss(es|ed)?|falls? short of|trails?)\b[^.;]{0,40}?"
     r"\b(estimates?|expectations|consensus|forecasts|views)\b|[- ]than[- ]expected (loss|profit|revenue|sales|earnings)",
     CatalystType.EARNINGS, 0.80),
    (r"\b(analysts?|upgrade[sd]?|downgrade[sd]?|price target|initiates? (coverage|at)|reiterates?|"
     r"(buy|sell|hold|neutral|outperform|underperform|overweight|underweight) rating)\b",
     CatalystType.ANALYST_REVISION, 0.55),
    (r"\b(guidance|outlook|forecast)\b", CatalystType.GUIDANCE, 0.85),
    (r"\b(earnings|quarterly (results|profit|revenue|sales)|q[1-4] (results|revenue|earnings|sales)|eps|"
     r"beats?|miss(es|ed)?|tops? estimates)\b", CatalystType.EARNINGS, 0.80),
    (r"\b(acquir(e|es|ed|ing)|acquisition|merger|merge|takeover|buyout|to buy|deal to buy|bid for)\b",
     CatalystType.M_AND_A, 0.80),
    (r"\b(lawsuit|sues?|sued|antitrust|probe|investigation|regulators?|fined?|penalty|subpoena|court|"
     r"ruling|settlement|doj|ftc|sec charges|class action|patent|recalls?|recalled|dismissal)\b", CatalystType.LEGAL_REGULATORY, 0.75),
    (r"\b(fda|approval|approves|clears)\b", CatalystType.LEGAL_REGULATORY, 0.70),
    (r"\b(launch(es|ed)?|unveil(s|ed)?|introduces?|introduced|new product|rolls? out|debuts?|releases?)\b",
     CatalystType.PRODUCT_LAUNCH, 0.45),
    (r"\b(buyback|repurchase|dividend|special payout)\b", CatalystType.CAPITAL_RETURN, 0.40),
    (r"\b(ceo|cfo|coo|chairman|chief executive|resigns?|steps down|appoint(s|ed)?|names new|names .* as|hires)\b",
     CatalystType.MANAGEMENT, 0.35),
    (r"\b(10-[KQ]|8-K|13[DFG]|S-1|form 4|proxy|files|filing)\b", CatalystType.SEC_FILING, 0.25),
    (r"\b(fed|fomc|cpi|inflation|tariffs?|recession|rate (hike|cut)s?|jobs report|payrolls|gdp|treasury yields)\b",
     CatalystType.MACRO_SHOCK, 0.60),
]]


def classify_catalyst(text: str) -> tuple[CatalystType, float]:
    for pattern, cat, impact in _CATALYST_RULES:
        if pattern.search(text):
            return cat, impact
    return CatalystType.OTHER, 0.2
