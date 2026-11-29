"""JSON contracts for stock (equity) mode: long-only shares in a cash account."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal
from uuid import uuid4

from pydantic import Field

from core.schemas import (
    AgentMeta,
    Contract,
    FilingsReport,
    FundamentalReport,
    OrderResult,
    RiskCheck,
    SentimentReport,
    Signed,
    utcnow,
)


class EquitySignals(Contract):
    """Price-based features, computed only from data up to the decision date."""

    close: float
    sma_fast: float
    sma_slow: float
    momentum_12_1: float  # return from ~12 months ago to ~1 month ago
    return_1m: float
    atr: float  # average true range, dollars
    atr_pct: float  # ATR / close
    vol_20d: float  # annualised realised vol
    high_52w: float
    pct_from_high: float  # close / 52-week high - 1 (<= 0)
    uptrend: bool  # close > slow MA and fast MA > slow MA


class EquityCandidate(Contract):
    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    ticker: str
    entry: float  # reference entry price (last close / quote)
    stop: float  # initial protective stop
    target: float | None  # profit target (None = trail only)
    risk_per_share: float  # entry - stop
    signals: EquitySignals
    trend_score: Signed  # momentum/trend factor in [-1, 1]
    justification: list[str]


class EquityReport(Contract):
    meta: AgentMeta
    ticker: str
    candidate: EquityCandidate | None
    reason: str | None = None  # why no candidate (e.g. not in an uptrend)


class ScoredEquity(Contract):
    candidate: EquityCandidate
    factor_scores: dict[str, Signed]
    weights: dict[str, float]
    composite: Signed
    conflicts: list[str]
    eligible: bool
    ineligible_reason: str | None = None


class EquityRiskDecision(Contract):
    meta: AgentMeta
    candidate_id: str
    ticker: str
    verdict: Literal["APPROVED", "VETOED"]
    veto_reasons: list[str]
    shares: int
    position_value: float
    capital_at_risk: float  # shares x (entry - stop)
    risk_pct_of_equity: float
    checks: list[RiskCheck]


class EquityOrder(Contract):
    client_order_id: str = Field(default_factory=lambda: f"eq-{uuid4().hex[:16]}")
    ticker: str
    side: Literal["buy", "sell"]
    shares: int = Field(gt=0)
    limit_price: float = Field(gt=0)
    time_in_force: Literal["day"] = "day"
    candidate_id: str | None = None
    reason: str = ""


class EquityPlanEntry(Contract):
    rank: int
    scored: ScoredEquity
    risk: EquityRiskDecision
    order: EquityOrder | None
    order_result: OrderResult | None = None


class EquityPlan(Contract):
    run_id: str
    as_of: datetime
    mode: Literal["paper", "live"]
    watchlist: list[str]
    candidates_considered: int
    entries: list[EquityPlanEntry]
    vetoed: list[EquityRiskDecision]
    rationale: list[str]
    no_trade_reason: str | None = None


class StockPosition(Contract):
    position_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    ticker: str
    shares: int
    entry_price: float
    entry_fees: float = 0.0
    opened_at: datetime = Field(default_factory=utcnow)
    stop: float
    target: float | None
    highest_close: float  # for the trailing stop
    atr_at_entry: float
    status: Literal["open", "closed"] = "open"
    exit_price: float | None = None
    exit_fees: float = 0.0
    closed_at: datetime | None = None
    close_reason: str | None = None
    realized_pnl: float | None = None  # net of fees


class StockAccount(Contract):
    cash: float
    equity: float
    start_of_day_equity: float
    positions: list[StockPosition]

    @property
    def daily_drawdown_pct(self) -> float:
        return max(0.0, 1 - self.equity / self.start_of_day_equity) if self.start_of_day_equity > 0 else 0.0


class EquityTickerState(Contract):
    ticker: str
    fundamental: FundamentalReport | None = None
    sentiment: SentimentReport | None = None
    filings: FilingsReport | None = None
    equity: EquityReport | None = None
    scored: ScoredEquity | None = None


class EquityState(Contract):
    run_id: str = Field(default_factory=lambda: uuid4().hex)
    as_of: datetime = Field(default_factory=utcnow)
    watchlist: list[str]
    vix: float | None = None
    account: StockAccount
    tickers: dict[str, EquityTickerState] = Field(default_factory=dict)
    plan: EquityPlan | None = None
    exits: list[OrderResult] = Field(default_factory=list)
    trades_today: int = 0
    as_of_date: date | None = None
