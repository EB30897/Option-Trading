from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from agents.fundamental import FundamentalAnalystAgent
from agents.orchestrator import ChiefOrchestratorAgent
from agents.risk import RiskManagerAgent
from agents.sentiment import NewsSentimentAgent, classify_catalyst, freshness, lexicon_polarity
from config.settings import Settings, load_settings
from core.schemas import (
    AccountState,
    AgentMeta,
    AgentStatus,
    CandidateTrade,
    CatalystType,
    CommitteeState,
    Direction,
    FairValueBias,
    FundamentalReport,
    Fundamentals,
    GreeksSnapshot,
    LegSpec,
    NewsItem,
    OptionKind,
    QuantReport,
    RiskRewardMetrics,
    ScoredHeadline,
    SentimentReport,
    StrategyType,
    TickerState,
    Verdict,
    VolatilityMetrics,
)
from data_feeds.base import NewsProvider, StaticMacroCalendar

CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
NOW = datetime.now(timezone.utc)
TODAY = NOW.date()


@pytest.fixture
def settings() -> Settings:
    return load_settings(CONFIG)


def account(equity: float = 100_000, sod: float | None = None) -> AccountState:
    return AccountState(equity=equity, start_of_day_equity=sod or equity, cash=equity, buying_power=equity)


def candidate(strategy: StrategyType = StrategyType.BULL_CALL_DEBIT, direction: Direction = Direction.BULLISH,
              max_loss: float = 300.0, delta: float = 40.0, theta: float = -5.0, vega: float = 10.0,
              pop: float = 0.45, win: float = 450.0, loss: float = 250.0, dte: int = 35,
              debit: float = 300.0, ticker: str = "AAPL") -> CandidateTrade:
    leg = LegSpec(occ_symbol="AAPL270101C00200000", kind=OptionKind.CALL, strike=200, side="buy", bid=2.9,
                  ask=3.1, mid=3.0, fill_price=3.05, iv=0.3, open_interest=5000, volume=1000, spread_pct=0.03)
    return CandidateTrade(
        ticker=ticker, strategy=strategy, direction=direction, expiration=TODAY + timedelta(days=dte), dte=dte,
        spot=200.0, legs=[leg],
        greeks=GreeksSnapshot(delta=delta, gamma=1.0, theta_usd_per_day=theta, vega_usd_per_vol_pt=vega,
                              rho_usd_per_pct=1.0, delta_dollars=delta * 200.0),
        risk=RiskRewardMetrics(net_debit=debit, max_profit=700.0, max_loss=max_loss, breakevens=[203.0],
                               pop_risk_neutral=pop, pop_forecast=pop, expected_value=50.0, ev_to_risk=0.17,
                               expected_win=win, expected_loss=loss, theoretical_value_bsm=300.0),
        quant_score=0.7, justification=[],
    )


def fundamental(earnings: date | None = None, bias: float = 0.3, status: AgentStatus = AgentStatus.OK) -> FundamentalReport:
    return FundamentalReport(meta=AgentMeta(agent="f", status=status), ticker="AAPL", health_score=65,
                             fair_value_bias=FairValueBias.FAIR, sub_scores={}, earnings_in_window=False,
                             next_earnings_date=earnings, window_days=60, directional_bias=bias)


def sentiment(signal: float = 0.3, macro: bool = False, headlines: list[ScoredHeadline] | None = None) -> SentimentReport:
    return SentimentReport(meta=AgentMeta(agent="s"), ticker="AAPL", polarity=signal, freshness_weight=0.9,
                           effective_signal=signal, dominant_catalyst=None, headlines=headlines or [],
                           macro_events_in_window=[], macro_risk_flag=macro, stale=False)


VOL = VolatilityMetrics(atm_iv=0.30, hv_30=0.28, iv_hv_ratio=1.07, iv_rank=40, iv_percentile=40,
                        iv_history_source="iv_history", forecast_vol=0.29, expected_move_1sd=10.0)


# ---- Risk manager ------------------------------------------------------------------------


def test_risk_approves_and_caps_at_max_risk_pct(settings: Settings) -> None:
    d = RiskManagerAgent(settings).evaluate(candidate(), account(), 15.0, fundamental(), sentiment(), VOL)
    assert d.verdict is Verdict.APPROVED, d.veto_reasons
    assert d.capital_at_risk <= 0.02 * 100_000
    assert d.contracts == int(0.02 * 100_000 // 300)  # Kelly exceeds cap here, so the cap binds
    assert d.stop_loss and d.take_profit
    assert d.take_profit.option_mark <= 3.0 + 0.8 * 7.0 + 1e-9  # TP can't exceed spread width


@pytest.mark.parametrize("vix,sod,reason", [(35.0, None, "vix_level"), (None, None, "vix_level"),
                                             (15.0, 104_000, "daily_drawdown")])
def test_circuit_breakers_veto(settings: Settings, vix: float | None, sod: float | None, reason: str) -> None:
    d = RiskManagerAgent(settings).evaluate(candidate(), account(sod=sod), vix, fundamental(), sentiment(), VOL)
    assert d.verdict is Verdict.VETOED and reason in d.veto_reasons and d.contracts == 0


def test_earnings_policy(settings: Settings) -> None:
    risk = RiskManagerAgent(settings)
    earn = fundamental(earnings=TODAY + timedelta(days=10))
    assert "earnings_policy" in risk.evaluate(candidate(), account(), 15, earn, sentiment(), VOL).veto_reasons
    # Unknown fundamentals => fail closed
    bad = fundamental(status=AgentStatus.ERROR)
    assert "earnings_policy" in risk.evaluate(candidate(), account(), 15, bad, sentiment(), VOL).veto_reasons
    settings.risk.earnings_policy = "spreads_only"
    assert risk.evaluate(candidate(), account(), 15, earn, sentiment(), VOL).verdict is Verdict.APPROVED
    naked = candidate(strategy=StrategyType.LONG_CALL)
    assert "earnings_policy" in risk.evaluate(naked, account(), 15, earn, sentiment(), VOL).veto_reasons


def test_negative_kelly_is_vetoed(settings: Settings) -> None:
    c = candidate(pop=0.2, win=100.0, loss=300.0)
    d = RiskManagerAgent(settings).evaluate(c, account(), 15, fundamental(), sentiment(), VOL)
    assert d.verdict is Verdict.VETOED and "position_size" in d.veto_reasons


def test_greek_limits_shrink_size(settings: Settings) -> None:
    # Each unit carries -$60/day theta; limit is 0.2% of $100k = $200/day -> at most 3 units.
    c = candidate(theta=-60.0, max_loss=100.0)
    d = RiskManagerAgent(settings).evaluate(c, account(), 15, fundamental(), sentiment(), VOL)
    assert d.verdict is Verdict.APPROVED and d.contracts == 3


def test_macro_haircut_halves_budget(settings: Settings) -> None:
    risk = RiskManagerAgent(settings)
    base = risk.evaluate(candidate(max_loss=100.0), account(), 15, fundamental(), sentiment(), VOL)
    cut = risk.evaluate(candidate(max_loss=100.0), account(), 15, fundamental(), sentiment(macro=True), VOL)
    assert cut.kelly_applied == pytest.approx(base.kelly_applied * 0.5)


# ---- Orchestrator ------------------------------------------------------------------------


def _ticker_state(cands: list[CandidateTrade], fund: FundamentalReport, sent: SentimentReport) -> TickerState:
    q = QuantReport(meta=AgentMeta(agent="q"), ticker="AAPL", spot=200, risk_free_rate=0.04, vol=VOL,
                    candidates=cands, rejected={})
    return TickerState(ticker="AAPL", fundamental=fund, sentiment=sent, quant=q)


def test_alignment_prefers_direction_agreeing_with_signals(settings: Settings) -> None:
    chief = ChiefOrchestratorAgent(settings, RiskManagerAgent(settings))
    bull = candidate()
    bear = candidate(strategy=StrategyType.BEAR_PUT_DEBIT, direction=Direction.BEARISH)
    scored = chief.score_ticker(_ticker_state([bull, bear], fundamental(bias=0.5), sentiment(0.5)))
    assert scored[0].candidate.direction is Direction.BULLISH
    assert scored[0].composite > scored[1].composite


def test_conflict_penalty_and_breaking_news_override(settings: Settings) -> None:
    chief = ChiefOrchestratorAgent(settings, RiskManagerAgent(settings))
    bull = candidate()
    s = chief.score_ticker(_ticker_state([bull], fundamental(bias=0.6), sentiment(-0.4)))[0]
    assert any("disagree" in c for c in s.conflicts)
    assert any("penalty" in a for a in s.adjustments)

    lawsuit = ScoredHeadline(news_id="1", headline="AAPL faces antitrust lawsuit", source="reuters",
                             published_at=NOW, catalyst=CatalystType.LEGAL_REGULATORY, polarity=-0.8,
                             impact=0.8, freshness_weight=0.95)
    s = chief.score_ticker(_ticker_state([bull], fundamental(bias=0.6), sentiment(-0.4, headlines=[lawsuit])))[0]
    assert not s.eligible and "opposes fresh high-impact news" in (s.ineligible_reason or "")
    assert s.weights["fundamental"] == 0.0


def test_build_plan_respects_trade_limit_and_one_per_ticker(settings: Settings) -> None:
    chief = ChiefOrchestratorAgent(settings, RiskManagerAgent(settings))
    cands = [candidate(max_loss=200.0) for _ in range(3)]
    state = CommitteeState(watchlist=["AAPL"], vix=15.0, account=account(),
                           tickers={"AAPL": _ticker_state(cands, fundamental(bias=0.5), sentiment(0.5))})
    plan = chief.build_plan(state)
    assert len(plan.entries) == 1
    assert plan.entries[0].order is not None and plan.entries[0].order.price_effect == "debit"
    assert chief.build_plan(state, trades_today=settings.scoring.max_trades_per_day).entries == []


# ---- Sentiment / fundamentals ---------------------------------------------------------------


def test_lexicon_and_catalysts() -> None:
    assert lexicon_polarity("Analyst upgrades AAPL, raises price target") > 0.5
    assert lexicon_polarity("AAPL faces antitrust lawsuit") < -0.5
    assert lexicon_polarity("AAPL did not miss estimates") > 0
    assert classify_catalyst("Company raises full-year guidance")[0] is CatalystType.GUIDANCE
    assert classify_catalyst("DOJ files antitrust lawsuit")[0] is CatalystType.LEGAL_REGULATORY


def test_freshness_half_life() -> None:
    assert freshness(NOW - timedelta(hours=12), NOW, 12.0) == pytest.approx(0.5)
    assert freshness(NOW - timedelta(hours=48), NOW, 12.0) == pytest.approx(1 / 16)


class _StaticNews(NewsProvider):
    def __init__(self, items: list[NewsItem]) -> None:
        self.items = items

    async def get_news(self, ticker: str, since: datetime) -> list[NewsItem]:
        return self.items


def test_stale_news_cannot_drive_a_trade(settings: Settings) -> None:
    old = NewsItem(id="x", ticker="AAPL", headline="Analyst upgrades AAPL to Buy", source="reuters",
                   published_at=NOW - timedelta(hours=60))
    agent = NewsSentimentAgent(settings, _StaticNews([old]), StaticMacroCalendar([]))
    state = CommitteeState(watchlist=["AAPL"], account=account())
    rep = asyncio.run(agent.run(state, "AAPL"))
    assert rep.polarity > 0 and rep.stale and rep.effective_signal == 0.0


def test_fundamental_scoring(settings: Settings) -> None:
    agent = FundamentalAnalystAgent(settings, provider=None)  # type: ignore[arg-type]
    strong = Fundamentals(ticker="AAPL", market_cap=1e12, forward_pe=18, eps_growth_yoy=0.25,
                          revenue_growth_yoy=0.15, free_cash_flow=5e10, debt_to_equity=0.4,
                          next_earnings_date=TODAY + timedelta(days=20))
    rep = agent.evaluate(strong, AgentMeta(agent="f"))
    assert rep.health_score > 70 and rep.fair_value_bias is FairValueBias.UNDERVALUED
    assert rep.directional_bias > 0.3 and rep.earnings_in_window
    sparse = agent.evaluate(Fundamentals(ticker="X"), AgentMeta(agent="f"))
    assert sparse.meta.status is AgentStatus.DEGRADED and sparse.health_score == 50


def test_lexicon_benchmark() -> None:
    """In-sample regression check on a hand-labelled set (see agents/lexicon.py docstring)."""
    path = Path(__file__).parent / "data" / "headlines.tsv"
    rows = [ln.rstrip("\n").split("\t") for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    pol_ok = sum((1 if p > 0.25 else -1 if p < -0.25 else 0) == int(lab)
                 for lab, _, h in rows for p in [lexicon_polarity(h)])
    cat_ok = sum(classify_catalyst(h)[0].value == cat for _, cat, h in rows)
    assert len(rows) >= 60
    assert pol_ok / len(rows) >= 0.95, pol_ok / len(rows)
    assert cat_ok / len(rows) >= 0.90, cat_ok / len(rows)
