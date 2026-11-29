"""
JSON contracts passed between agents.

Every agent consumes and produces only these models. They are the single source of
truth for (a) inter-agent hand-offs via :class:`CommitteeState`, (b) the SQLite audit
trail (each model is persisted with ``model_dump_json``), and (c) the optional LLM
layer, whose structured outputs are validated against the same models.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from enum import StrEnum
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

Probability = Annotated[float, Field(ge=0.0, le=1.0)]
Signed = Annotated[float, Field(ge=-1.0, le=1.0)]
Score100 = Annotated[float, Field(ge=0.0, le=100.0)]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Contract(BaseModel):
    """Base for every schema: unknown fields are an error, not silently dropped."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, ser_json_inf_nan="constants")


# ======================================================================================
# Market / reference data (produced by data_feeds adapters)
# ======================================================================================


class OptionKind(StrEnum):
    CALL = "call"
    PUT = "put"


class Quote(Contract):
    symbol: str
    last: float
    bid: float | None = None
    ask: float | None = None
    timestamp: datetime = Field(default_factory=utcnow)


class Bar(Contract):
    day: date
    open: float
    high: float
    low: float
    close: float
    volume: int


class OptionContract(Contract):
    symbol: str  # OCC symbol, e.g. AAPL261218C00200000
    underlying: str
    kind: OptionKind
    strike: float
    expiration: date
    bid: float
    ask: float
    last: float | None = None
    volume: int = 0
    open_interest: int = 0
    vendor_iv: float | None = None  # informational only; we re-solve IV ourselves

    @computed_field  # type: ignore[prop-decorator]
    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def spread_pct(self) -> float:
        """Bid-ask width as a fraction of mid (inf when there is no two-sided market)."""
        m = self.mid
        return (self.ask - self.bid) / m if m > 0 and self.bid > 0 else math.inf


class OptionChain(Contract):
    underlying: str
    spot: float
    as_of: datetime
    contracts: list[OptionContract]


class Fundamentals(Contract):
    ticker: str
    sector: str | None = None
    market_cap: float | None = None
    pe_ttm: float | None = None
    forward_pe: float | None = None
    eps_growth_yoy: float | None = None  # 0.12 == +12%
    revenue_growth_yoy: float | None = None
    free_cash_flow: float | None = None  # trailing twelve months, USD
    debt_to_equity: float | None = None  # 0.8 == 80%
    dividend_yield: float = 0.0  # continuous-yield approximation for pricing
    next_earnings_date: date | None = None
    as_of: datetime = Field(default_factory=utcnow)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def fcf_yield(self) -> float | None:
        if self.free_cash_flow is None or not self.market_cap:
            return None
        return self.free_cash_flow / self.market_cap


class NewsItem(Contract):
    id: str
    ticker: str
    headline: str
    summary: str = ""
    source: str = "unknown"
    published_at: datetime
    url: str | None = None


class MacroEventKind(StrEnum):
    FOMC = "FOMC"
    CPI = "CPI"
    NFP = "NFP"
    PCE = "PCE"
    GDP = "GDP"
    OTHER = "OTHER"


class MacroEvent(Contract):
    name: str
    kind: MacroEventKind
    scheduled_at: datetime
    importance: Literal["low", "medium", "high"] = "high"


# ======================================================================================
# Agent outputs
# ======================================================================================


class AgentStatus(StrEnum):
    OK = "ok"
    DEGRADED = "degraded"  # ran with missing inputs; output is lower confidence
    ERROR = "error"


class AgentMeta(Contract):
    agent: str
    ticker: str | None = None
    started_at: datetime = Field(default_factory=utcnow)
    latency_ms: float = 0.0
    status: AgentStatus = AgentStatus.OK
    error: str | None = None
    reasoning: list[str] = Field(default_factory=list)  # human-readable audit bullets


# ---- Agent 1: Fundamental Analyst -----------------------------------------------------


class FairValueBias(StrEnum):
    UNDERVALUED = "Undervalued"
    FAIR = "Fair"
    OVERVALUED = "Overvalued"


class FundamentalReport(Contract):
    meta: AgentMeta
    ticker: str
    health_score: Score100
    fair_value_bias: FairValueBias
    sub_scores: dict[str, Score100]
    earnings_in_window: bool
    next_earnings_date: date | None
    window_days: int  # the max DTE the earnings check was evaluated against
    directional_bias: Signed  # (+) bullish tilt from fundamentals, (-) bearish
    dividend_yield: float = 0.0


# ---- Agent 2: News & Sentiment --------------------------------------------------------


class CatalystType(StrEnum):
    EARNINGS = "earnings"
    GUIDANCE = "guidance"
    ANALYST_REVISION = "analyst_revision"
    PRODUCT_LAUNCH = "product_launch"
    M_AND_A = "m_and_a"
    LEGAL_REGULATORY = "legal_regulatory"
    MANAGEMENT = "management"
    CAPITAL_RETURN = "capital_return"
    SEC_FILING = "sec_filing"
    MACRO_SHOCK = "macro_shock"
    OTHER = "other"


class ScoredHeadline(Contract):
    news_id: str
    headline: str
    source: str
    published_at: datetime
    catalyst: CatalystType
    polarity: Signed
    impact: Probability  # how market-moving the catalyst class is
    freshness_weight: Probability  # exp(-ln2 * age / half_life)
    classifier: Literal["lexicon", "llm"] = "lexicon"


class SentimentReport(Contract):
    meta: AgentMeta
    ticker: str
    polarity: Signed  # freshness- and impact-weighted mean polarity
    freshness_weight: Probability  # weight of the freshest material headline
    effective_signal: Signed  # polarity * aggregate freshness (what scoring uses)
    dominant_catalyst: CatalystType | None
    headlines: list[ScoredHeadline]
    macro_events_in_window: list[MacroEvent]
    macro_risk_flag: bool
    stale: bool  # True => no headline fresh enough to act on


# ---- Agent 6: Filings (SEC EDGAR) -------------------------------------------------------


class FilingEvent(Contract):
    form: str
    filed: date
    items: list[str]
    descriptions: list[str]
    severity: Literal["red", "amber", "info"]
    url: str


class FilingsReport(Contract):
    meta: AgentMeta
    ticker: str
    lookback_days: int
    events: list[FilingEvent]
    red_flags: list[str]  # e.g. "4.02 Non-reliance on previously issued financial statements (2026-11-20)"
    amber_flags: list[str]
    brief: str | None = None  # optional RAG summary of recent filings, with [n] citations
    brief_sources: list[str] = Field(default_factory=list)


# ---- Agent 3: Options Quant -----------------------------------------------------------


class StrategyType(StrEnum):
    LONG_CALL = "long_call"
    LONG_PUT = "long_put"
    BULL_CALL_DEBIT = "bull_call_debit_spread"
    BEAR_PUT_DEBIT = "bear_put_debit_spread"
    BULL_PUT_CREDIT = "bull_put_credit_spread"
    BEAR_CALL_CREDIT = "bear_call_credit_spread"


class Direction(StrEnum):
    BULLISH = "bullish"
    BEARISH = "bearish"

    @property
    def sign(self) -> int:
        return 1 if self is Direction.BULLISH else -1


class VolatilityMetrics(Contract):
    atm_iv: float
    hv_30: float
    iv_hv_ratio: float
    iv_rank: Score100
    iv_percentile: Score100
    iv_history_source: Literal["iv_history", "hv_proxy"]
    forecast_vol: float  # the vol used for real-world EV / PoP (target expiry)
    forecast_method: str = "blend"  # blend | har | garch | ensemble (after IV shrinkage)
    expected_move_1sd: float  # USD, to the candidate expiry nearest the target DTE
    smile_skew: float | None = None  # d(sigma^2)/d ln(K/F) of the fitted smile (target expiry)
    smile_rmse_vol: float | None = None


class LegSpec(Contract):
    occ_symbol: str
    kind: OptionKind
    strike: float
    side: Literal["buy", "sell"]
    ratio: int = 1
    bid: float
    ask: float
    mid: float
    fill_price: float  # modelled entry price incl. slippage
    iv: float
    open_interest: int
    volume: int
    spread_pct: float


class GreeksSnapshot(Contract):
    """Greeks for ONE strategy unit (one contract per leg), in USD where noted."""

    delta: float  # share-equivalent (x100 already applied)
    gamma: float
    theta_usd_per_day: float
    vega_usd_per_vol_pt: float
    rho_usd_per_pct: float
    delta_dollars: float  # delta * spot


class RiskRewardMetrics(Contract):
    """Per strategy unit (one contract per leg), USD."""

    net_debit: float  # >0 pay, <0 receive
    max_profit: float  # math.inf allowed for long calls
    max_loss: float  # positive number = capital at risk
    breakevens: list[float]
    pop_risk_neutral: Probability
    pop_forecast: Probability
    expected_value: float
    ev_to_risk: float  # EV / max_loss
    expected_win: float
    expected_loss: float
    theoretical_value_bsm: float  # model value at leg IVs (mid-market fair value)
    theoretical_value_american: float | None = None  # FDM value (early exercise)
    early_exercise_premium: float | None = None
    forecast_vol: float | None = None  # horizon-specific forecast used for this candidate
    pop_model: Literal["smile", "flat"] = "flat"


class CandidateTrade(Contract):
    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    ticker: str
    strategy: StrategyType
    direction: Direction
    expiration: date
    dte: int
    spot: float
    legs: list[LegSpec]
    greeks: GreeksSnapshot
    risk: RiskRewardMetrics
    quant_score: Probability
    justification: list[str]

    @property
    def is_credit(self) -> bool:
        return self.risk.net_debit < 0


class QuantReport(Contract):
    meta: AgentMeta
    ticker: str
    spot: float
    risk_free_rate: float
    vol: VolatilityMetrics | None
    candidates: list[CandidateTrade]  # ranked best-first
    rejected: dict[str, int]  # rejection reason -> count (liquidity, pricing, ...)


# ---- Agent 4: Risk & Portfolio Manager ------------------------------------------------


class Verdict(StrEnum):
    APPROVED = "APPROVED"
    VETOED = "VETOED"


class RiskCheck(Contract):
    name: str
    passed: bool
    value: float | str | None = None
    limit: float | str | None = None
    detail: str = ""


class ExitRule(Contract):
    """Exit trigger on the strategy's per-share mark, plus an underlying-price guard."""

    option_mark: float  # per-share net value of the position at which to act
    underlying_price: float | None = None
    description: str


class PortfolioGreeks(Contract):
    delta_dollars: float = 0.0
    gamma: float = 0.0
    theta_usd_per_day: float = 0.0
    vega_usd_per_vol_pt: float = 0.0


class RiskDecision(Contract):
    meta: AgentMeta
    candidate_id: str
    ticker: str
    verdict: Verdict
    veto_reasons: list[str]
    contracts: int
    capital_at_risk: float
    kelly_full: float
    kelly_applied: float
    risk_pct_of_equity: float
    stop_loss: ExitRule | None
    take_profit: ExitRule | None
    portfolio_after: PortfolioGreeks | None
    checks: list[RiskCheck]


# ---- Agent 5: Chief Orchestrator ------------------------------------------------------


class ScoredCandidate(Contract):
    candidate: CandidateTrade
    factor_scores: dict[str, Signed]  # each factor aligned to the trade's direction
    weights: dict[str, float]
    composite: Signed
    conflicts: list[str]
    adjustments: list[str]
    eligible: bool
    ineligible_reason: str | None = None


class OrderLeg(Contract):
    occ_symbol: str
    side: Literal["buy", "sell"]
    quantity: int
    position_intent: Literal["buy_to_open", "sell_to_open", "buy_to_close", "sell_to_close"]


class OrderRequest(Contract):
    client_order_id: str = Field(default_factory=lambda: f"occ-{uuid4().hex[:16]}")
    ticker: str
    strategy: StrategyType
    legs: list[OrderLeg]
    order_type: Literal["limit"] = "limit"
    limit_price: float  # per-share net price, always positive
    price_effect: Literal["debit", "credit"]
    time_in_force: Literal["day"] = "day"
    candidate_id: str

    @field_validator("limit_price")
    @classmethod
    def _positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("limit_price must be positive; use price_effect for direction")
        return round(v, 2)


class OrderStatus(StrEnum):
    ACCEPTED = "accepted"  # working at the broker, not (fully) filled yet
    FILLED = "filled"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    EXPIRED = "expired"  # day order not filled by the close
    DRY_RUN = "dry_run"


class OrderResult(Contract):
    client_order_id: str
    broker: str
    broker_order_id: str | None
    status: OrderStatus
    paper: bool
    fill_price: float | None = None
    fees: float = 0.0
    message: str = ""
    submitted_at: datetime = Field(default_factory=utcnow)


class PlanEntry(Contract):
    rank: int
    scored: ScoredCandidate
    risk: RiskDecision
    order: OrderRequest | None
    order_result: OrderResult | None = None


class TradePlan(Contract):
    run_id: str
    as_of: datetime
    mode: Literal["paper", "live"]
    watchlist: list[str]
    candidates_considered: int
    entries: list[PlanEntry]
    vetoed: list[RiskDecision]
    rationale: list[str]
    no_trade_reason: str | None = None


# ======================================================================================
# Portfolio state and the shared committee blackboard
# ======================================================================================


class Position(Contract):
    position_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    candidate_id: str
    ticker: str
    strategy: StrategyType
    legs: list[LegSpec]
    contracts: int
    entry_price: float  # per-share net debit (>0) or credit (<0)
    opened_at: datetime = Field(default_factory=utcnow)
    greeks_per_unit: GreeksSnapshot
    max_loss_per_unit: float
    stop_loss: ExitRule | None = None
    take_profit: ExitRule | None = None
    status: Literal["open", "closing", "closed"] = "open"
    entry_fees: float = 0.0
    exit_fees: float = 0.0
    exit_price: float | None = None
    closed_at: datetime | None = None
    close_reason: str | None = None
    realized_pnl: float | None = None  # net of fees
    reconcile_issue: str | None = None


class AccountState(Contract):
    equity: float
    start_of_day_equity: float
    cash: float
    buying_power: float
    positions: list[Position] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def daily_drawdown_pct(self) -> float:
        if self.start_of_day_equity <= 0:
            return 0.0
        return max(0.0, (self.start_of_day_equity - self.equity) / self.start_of_day_equity)

    def open_positions(self) -> list[Position]:
        """Positions still carrying risk (including ones with a working close order)."""
        return [p for p in self.positions if p.status in ("open", "closing")]


class TickerState(Contract):
    ticker: str
    fundamental: FundamentalReport | None = None
    sentiment: SentimentReport | None = None
    quant: QuantReport | None = None
    filings: FilingsReport | None = None
    scored: list[ScoredCandidate] = Field(default_factory=list)


class CommitteeState(Contract):
    """The shared blackboard every agent reads from and writes its slice into."""

    run_id: str = Field(default_factory=lambda: uuid4().hex)
    as_of: datetime = Field(default_factory=utcnow)
    watchlist: list[str]
    vix: float | None = None
    vix3m: float | None = None
    account: AccountState
    tickers: dict[str, TickerState] = Field(default_factory=dict)
    risk_decisions: list[RiskDecision] = Field(default_factory=list)
    plan: TradePlan | None = None
