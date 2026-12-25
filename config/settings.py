"""Typed configuration loaded from ``config.yaml``. Secrets come only from env vars."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.schemas import MacroEventKind


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- providers ------------------------------------------------------------------------


class TradierCfg(_Cfg):
    base_url: str = "https://sandbox.tradier.com/v1"
    stream_base_url: str = "https://sandbox.tradier.com/v1"
    ws_url: str = "wss://ws.tradier.com/v1/markets/events"
    api_key_env: str = "TRADIER_API_KEY"
    account_id_env: str = "TRADIER_ACCOUNT_ID"

    def api_key(self) -> str:
        return _require_env(self.api_key_env)


class FinnhubCfg(_Cfg):
    base_url: str = "https://finnhub.io/api/v1"
    api_key_env: str = "FINNHUB_API_KEY"

    def api_key(self) -> str:
        return _require_env(self.api_key_env)


class AlpacaCfg(_Cfg):
    base_url: str = "https://paper-api.alpaca.markets"
    key_id_env: str = "ALPACA_API_KEY_ID"
    secret_env: str = "ALPACA_API_SECRET_KEY"


class ProvidersCfg(_Cfg):
    market_data: Literal["synthetic", "tradier"] = "synthetic"
    fundamentals: Literal["synthetic", "finnhub"] = "synthetic"
    news: Literal["synthetic", "finnhub"] = "synthetic"
    broker: Literal["paper", "alpaca_paper", "tradier_sandbox"] = "paper"
    synthetic_seed: int = 7
    tradier: TradierCfg = TradierCfg()
    finnhub: FinnhubCfg = FinnhubCfg()
    alpaca: AlpacaCfg = AlpacaCfg()


class MacroEventCfg(_Cfg):
    name: str
    kind: MacroEventKind
    scheduled_at: datetime
    importance: Literal["low", "medium", "high"] = "high"


# ---- agents ---------------------------------------------------------------------------


class FundamentalCfg(_Cfg):
    # Piecewise-linear scoring anchors: value at which a metric scores 0 and 100.
    eps_growth_anchors: tuple[float, float] = (-0.10, 0.30)
    revenue_growth_anchors: tuple[float, float] = (-0.05, 0.25)
    fcf_yield_anchors: tuple[float, float] = (0.0, 0.06)
    debt_to_equity_anchors: tuple[float, float] = (2.5, 0.0)  # lower is better
    forward_pe_anchors: tuple[float, float] = (60.0, 12.0)  # lower is better
    sub_score_weights: dict[str, float] = {
        "eps_growth": 0.25,
        "revenue_growth": 0.20,
        "fcf_yield": 0.20,
        "leverage": 0.15,
        "valuation": 0.20,
    }
    peg_undervalued_below: float = 1.0
    peg_overvalued_above: float = 2.5


class SentimentCfg(_Cfg):
    lookback_hours: float = 72.0
    half_life_hours: float = 12.0
    min_actionable_freshness: float = 0.25
    macro_window_days: int = 2
    source_weights: dict[str, float] = {"default": 1.0}


class LiquidityCfg(_Cfg):
    max_spread_pct: float = 0.05
    min_open_interest: int = 500
    min_volume: int = 100


class ForecastCfg(_Cfg):
    method: Literal["blend", "har", "garch", "ensemble"] = "ensemble"
    shrink_to_iv: float = Field(0.3, ge=0.0, le=1.0)  # final = (1-s)*model + s*ATM IV
    hv_weight: float = Field(0.5, ge=0.0, le=1.0)  # only for method=blend / fallback
    min_obs: int = 120
    lookback_days: int = 500
    rv_estimator: Literal["close_to_close", "garman_klass"] = "garman_klass"


class SmileCfg(_Cfg):
    enabled: bool = True
    min_points: int = 5
    fit_width_sd: float = 2.5
    # Shape of the *forecast* (real-world) distribution. The market smile is risk-neutral
    # and carries a skew premium; using its shape for the forecast made high-PoP credit
    # spreads look safer than they were in walk-forward tests (see README section 6).
    forecast_shape: Literal["flat", "market"] = "flat"


class QuantCfg(_Cfg):
    dte_min: int = 14
    dte_max: int = 60
    target_dte: int = 35
    liquidity: LiquidityCfg = LiquidityCfg()
    long_leg_delta: tuple[float, float] = (0.35, 0.65)
    credit_short_leg_delta: tuple[float, float] = (0.15, 0.35)
    spread_width_pct: list[float] = [0.025, 0.05]
    slippage_frac_of_half_spread: float = 0.5
    hv_window: int = 30
    forecast: "ForecastCfg" = Field(default_factory=lambda: ForecastCfg())
    smile: "SmileCfg" = Field(default_factory=lambda: SmileCfg())
    min_pop_forecast: float = 0.30
    min_ev_to_risk: float = 0.0
    max_candidates_per_ticker: int = 5
    use_american_fdm: bool = True
    iv_history_min_obs: int = 60


class ExitCfg(_Cfg):
    debit_stop_loss_pct: float = 0.50
    debit_take_profit_pct: float = 1.00
    credit_take_profit_pct: float = 0.50
    credit_stop_loss_multiple: float = 2.0
    # Stops on mid avoid spread-induced false stops; targets on the executable
    # (natural) price so a "hit" is one you could actually take.
    stop_trigger: Literal["mid", "natural"] = "mid"
    target_trigger: Literal["mid", "natural"] = "natural"
    confirm_ticks: int = Field(2, ge=1)  # consecutive streamed evaluations before acting
    max_quote_age_s: float = 15.0  # ignore stale option quotes in the streaming monitor


class PaperFillCfg(_Cfg):
    fill_prob_at_mid: float = Field(0.3, ge=0.0, le=1.0)  # per attempt, limit exactly at mid
    commission_per_contract: float = 0.65
    fee_per_order: float = 0.0
    seed: int | None = None


class ExecutionCfg(_Cfg):
    paper: PaperFillCfg = PaperFillCfg()
    reconcile: bool = True


class RegimeCfg(_Cfg):
    # From research/FINDINGS.md section 3: standing aside from short premium when VIX > VIX3M
    # improved risk-adjusted short-vol returns in both halves of 2016-2026.
    block_short_premium_in_backwardation: bool = True
    backwardation_threshold: float = 1.0  # VIX / VIX3M above this = backwardation


class RiskCfg(_Cfg):
    max_risk_per_trade_pct: float = Field(0.02, gt=0, le=0.05)
    kelly_fraction: float = Field(0.25, gt=0, le=1.0)
    sizing: Literal["kelly", "fixed_fractional"] = "kelly"
    max_net_delta_pct_equity: float = 0.50
    max_daily_theta_pct_equity: float = 0.002
    max_vega_pct_equity: float = 0.01
    max_daily_drawdown_pct: float = 0.03
    vix_halt_level: float = 30.0
    max_open_positions: int = 5
    max_positions_per_ticker: int = 1
    max_contracts_per_trade: int = 20
    earnings_policy: Literal["avoid", "spreads_only", "allow"] = "avoid"
    macro_event_size_haircut: float = Field(0.5, ge=0.0, le=1.0)
    exits: ExitCfg = ExitCfg()
    regime: RegimeCfg = RegimeCfg()


class ConflictCfg(_Cfg):
    disagreement_threshold: float = 0.35
    min_signal: float = 0.10  # both signals must be at least this strong to "disagree"
    disagreement_penalty: float = 0.15
    breaking_news_impact: float = 0.75
    breaking_news_min_freshness: float = 0.6


class ScoringCfg(_Cfg):
    weights: dict[str, float] = {
        "fundamental": 0.20,
        "sentiment": 0.25,
        "quant_edge": 0.35,
        "volatility": 0.20,
    }
    ev_to_risk_scale: float = 0.15
    min_composite: float = 0.15
    max_trades_per_day: int = 2
    conflict: ConflictCfg = ConflictCfg()

    @model_validator(mode="after")
    def _weights(self) -> "ScoringCfg":
        required = {"fundamental", "sentiment", "quant_edge", "volatility"}
        if set(self.weights) != required:
            raise ValueError(f"scoring.weights must define exactly {sorted(required)}")
        if any(w < 0 for w in self.weights.values()) or sum(self.weights.values()) <= 0:
            raise ValueError("scoring.weights must be non-negative and not all zero")
        return self


class LLMCfg(_Cfg):
    enabled: bool = False
    model: str = "claude-opus-5-5"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    max_headlines: int = 25  # per ticker per cycle
    timeout_s: float = 60.0
    # --- cost controls
    mode: Literal["all", "ambiguous_only"] = "ambiguous_only"
    ambiguity_threshold: float = 0.35  # lexicon |polarity| below this (or catalyst OTHER) -> ask the LLM
    batch_window_s: float = 0.25  # coalesce concurrent tickers into one request
    max_headlines_per_request: int = 60
    max_requests_per_day: int = 200
    max_headlines_per_day: int = 3000
    max_cost_usd_per_day: float = 5.0
    price_input_per_mtok: float = 4.0  # USD; Claude Opus 5.5 list price - update if you change model
    price_output_per_mtok: float = 20.0


class RagCfg(_Cfg):
    store_path: Path = Path("data/rag.db")
    embedder: Literal["hashing", "voyage"] = "hashing"
    embed_model: str | None = None  # voyage model, e.g. voyage-finance-2
    llm: bool = True  # use Claude for cited answers when ANTHROPIC_API_KEY is set
    model: str = "claude-opus-5-5"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"


class FilingsCfg(_Cfg):
    enabled: bool = True
    lookback_days: int = 10  # 8-K events this recent are considered "live"
    fail_closed: bool = False  # True: veto when EDGAR can't be reached
    amber_size_haircut: float = Field(0.5, ge=0.0, le=1.0)
    brief: bool = False  # RAG-generated filing brief per candidate ticker (LLM cost)


class StorageCfg(_Cfg):
    sqlite_path: Path = Path("data/audit.db")


class LiveCfg(_Cfg):
    reevaluate_every_s: float = 300.0
    reprice_trigger_pct: float = 0.01
    monitor_every_s: float = 30.0


class RuntimeCfg(_Cfg):
    max_parallel_tickers: int = 5
    agent_timeout_s: float = 30.0
    account_equity_fallback: float = 100_000.0


class StockSignalCfg(_Cfg):
    fast_ma: int = 50
    slow_ma: int = 200
    momentum_lookback: int = 252  # ~12 months
    momentum_skip: int = 21  # skip the latest month (short-term reversal)
    atr_period: int = 14


class StockRiskCfg(_Cfg):
    risk_per_trade_pct: float = Field(0.01, gt=0, le=0.03)  # equity lost if the initial stop is hit
    max_position_pct: float = Field(0.20, gt=0, le=1.0)  # cap on one position's value
    cash_reserve_pct: float = Field(0.05, ge=0, le=0.5)  # never deploy the last 5% of equity
    max_positions: int = 8
    max_trades_per_day: int = 3
    stop_atr_multiple: float = 2.5
    take_profit_r: float | None = 3.0  # target at entry + 3 x risk; None = trailing stop only
    trailing_atr_multiple: float = 3.0  # stop ratchets up to highest close - 3 x ATR
    max_hold_days: int = 60
    avoid_earnings_days: int = 5  # no new entry when earnings are this close
    commission_per_order: float = 1.0  # USD per order (check your broker's US-share fee)
    limit_buffer_pct: float = 0.002  # buy limit = ask x (1 + buffer)
    vix_halt_level: float | None = 35.0  # None disables the VIX circuit breaker for stocks


class StocksCfg(_Cfg):
    signals: StockSignalCfg = StockSignalCfg()
    require_uptrend: bool = True  # only buy stocks above their 200-day average with 50 > 200
    min_momentum: float = 0.0  # 12-1 month return must exceed this
    weights: dict[str, float] = {"fundamental": 0.20, "sentiment": 0.20, "trend": 0.45, "volatility": 0.15}
    min_composite: float = 0.10
    risk: StockRiskCfg = StockRiskCfg()
    starting_cash: float = 10_000.0  # paper account size


class PaperRecordCfg(_Cfg):
    """The forward paper test. The rules are frozen into the record when it starts."""

    provider: Literal["tiingo"] = "tiingo"
    api_key_env: str = "TIINGO_API_KEY"
    benchmark: str = "SPY"
    slippage_bps: float = 5.0
    fx_bps: float = 25.0  # AUD <-> USD conversion charged on every buy and sell
    min_days: int = 126  # about six months of trading days
    min_trades: int = 30
    universe: list[str] = []


class Settings(_Cfg):
    mode: Literal["paper", "live"] = "paper"
    asset_class: Literal["stocks", "options"] = "stocks"
    stocks: StocksCfg = StocksCfg()
    paper_record: PaperRecordCfg = PaperRecordCfg()
    watchlist: list[str]
    risk_free_rate: float = 0.04
    vix_symbol: str = "VIX"
    vix3m_symbol: str = "VIX3M"
    providers: ProvidersCfg = ProvidersCfg()
    macro_calendar: list[MacroEventCfg] = []
    runtime: RuntimeCfg = RuntimeCfg()
    fundamental: FundamentalCfg = FundamentalCfg()
    sentiment: SentimentCfg = SentimentCfg()
    quant: QuantCfg = QuantCfg()
    risk: RiskCfg = RiskCfg()
    scoring: ScoringCfg = ScoringCfg()
    llm: LLMCfg = LLMCfg()
    execution: ExecutionCfg = ExecutionCfg()
    rag: RagCfg = RagCfg()
    filings: FilingsCfg = FilingsCfg()
    storage: StorageCfg = StorageCfg()
    live: LiveCfg = LiveCfg()

    @model_validator(mode="after")
    def _guard_live(self) -> "Settings":
        # Live trading needs BOTH the yaml switch and an explicit env-var acknowledgement.
        if self.mode == "live" and os.environ.get("OPTIONS_COMMITTEE_ALLOW_LIVE") != "I_UNDERSTAND_THE_RISK":
            raise ValueError(
                "mode=live refused: set OPTIONS_COMMITTEE_ALLOW_LIVE=I_UNDERSTAND_THE_RISK to override. "
                "Paper trading is the default."
            )
        self.watchlist = [t.upper().strip() for t in self.watchlist]
        return self


def _require_env(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        raise RuntimeError(f"environment variable {name} is not set")
    return val


def load_settings(path: str | Path = "config/config.yaml") -> Settings:
    path = Path(path)
    # Keys from the project's git-ignored .env (real environment variables win).
    from core.envfile import load_env_file

    if os.environ.get("OPTIONS_COMMITTEE_OFFLINE") != "1":
        load_env_file(path.resolve().parent.parent / ".env")
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    settings = Settings.model_validate(raw)
    # Relative storage paths are anchored at the project root (parent of config/).
    root = path.resolve().parent.parent
    if not settings.storage.sqlite_path.is_absolute():
        settings.storage.sqlite_path = root / settings.storage.sqlite_path
    if not settings.rag.store_path.is_absolute():
        settings.rag.store_path = root / settings.rag.store_path
    if os.environ.get("OPTIONS_COMMITTEE_OFFLINE") == "1":
        settings.filings.enabled = False  # tests / air-gapped runs: no EDGAR calls
    return settings
