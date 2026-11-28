# Options Committee

A modular, asyncio-based, **paper-first** options trading system in which five narrow agents
exchange strict Pydantic/JSON contracts to find, validate, size and rank the day's
highest-conviction trades on liquid large-cap names.

> **Read this first.** This is research and paper-trading software. It ships with a
> *synthetic* market so it runs offline. Nothing here has been validated against live
> data or backtested, and model edge (EV) is only as good as the volatility forecast
> behind it. The real vendor and broker adapters were written to the vendors' documented
> APIs but have **not** been run against live accounts. Test each one with 1-lot paper
> orders before you trust it.

---

## 1. Architecture

```mermaid
flowchart LR
    subgraph Feeds["data_feeds/ (adapters)"]
        MD[MarketDataProvider<br/>Tradier / Synthetic<br/>REST + WebSocket]
        FD[FundamentalsProvider<br/>Finnhub / Synthetic<br/>(cached per cycle)]
        NW[NewsProvider<br/>Finnhub / Synthetic]
        MC[Macro calendar<br/>config.yaml]
    end

    subgraph Parallel["Per ticker - asyncio.gather (tickers in parallel, semaphore-bounded)"]
        A1[1 · Fundamental Analyst<br/>health 0-100 · fair-value bias<br/>earnings-in-window]
        A2[2 · News & Sentiment<br/>polarity · catalyst · freshness decay<br/>optional Claude classifier]
        A3[3 · Options Quant<br/>IV solve · BSM/FDM · Greeks<br/>IV vs HV · IVR · PoP · EV · liquidity]
    end

    FD --> A1
    NW --> A2
    MC --> A2
    MD --> A3
    FD --> A3

    A1 & A2 & A3 -->|FundamentalReport / SentimentReport / QuantReport| BB[(CommitteeState<br/>shared JSON blackboard)]
    BB --> A5[5 · Chief Orchestrator<br/>direction-aligned weighted score<br/>conflict resolution]
    A5 -->|ranked ScoredCandidates| A4{4 · Risk Manager<br/>VETO power}
    A4 -->|RiskDecision: APPROVED + size, stop, target| A5
    A5 -->|TradePlan + OrderRequest| EX[execution/<br/>PaperBroker default<br/>Alpaca paper / Tradier sandbox]
    BB & A4 & A5 & EX --> DB[(SQLite audit trail<br/>storage/audit.py)]
    MD -. quote stream .-> LOOP[live loop: re-evaluate on move<br/>monitor stops / targets]
    LOOP --> BB
```

ASCII view of one cycle:

```
 account + VIX snapshot ──► CommitteeState(run_id, watchlist, account, vix)
                                   │
          ┌────────────────────────┼─────────────────────────┐   for every ticker,
          ▼                        ▼                         ▼   concurrently
  [1] Fundamental          [2] News/Sentiment          [3] Options Quant
  health, bias, earnings   polarity x freshness,       chain → liquidity filter → own IV solve
                           catalyst, macro flag        → structures → BSM/FDM, Greeks,
                                                         PoP, EV, breakevens → ranked
          └────────────────────────┼─────────────────────────┘
                                   ▼
                     [5] Chief Orchestrator: per-candidate factors in [-1,1]
                         aligned to trade direction × config weights,
                         breaking-news override, disagreement penalty
                                   │ ranked eligible candidates (best first)
                                   ▼
                     [4] Risk Manager (fail-closed): breakers, earnings policy,
                         Kelly / fixed-fractional sizing ≤ 2%, Greek limits
                         (shrinks size to fit), buying power → APPROVED | VETOED
                                   │ shadow portfolio updated after each approval
                                   ▼
                     TradePlan → OrderRequest → Broker (paper) → SQLite
```

**Why the Risk Manager sits *inside* the orchestrator's loop:** approvals are made one at a
time against a shadow copy of the portfolio, so the second trade is sized and Greek-checked
with the first one already in the book.

## 2. Directory structure

```
options_committee/
├── main.py                  # Committee: concurrent cycle, execution, live loop, console report
├── config/
│   ├── config.yaml          # all weights, limits, watchlist, providers (no secrets)
│   └── settings.py          # typed loader (Pydantic); live-mode guard
├── core/
│   └── schemas.py           # every inter-agent JSON contract + CommitteeState blackboard
├── agents/
│   ├── base.py              # timeout + error isolation + audit metadata
│   ├── fundamental.py       # Agent 1
│   ├── sentiment.py         # Agent 2 (lexicon + optional LLM)
│   ├── quant_agent.py       # Agent 3
│   ├── risk.py              # Agent 4 (veto, sizing, exits)
│   └── orchestrator.py      # Agent 5 (scoring, conflicts, plan)
├── quant/
│   ├── options_math.py      # BSM, Greeks, IV, CN-FDM American, CRR, HV, IVR, PoP, EV, Kelly
│   └── strategies.py        # liquidity filter, structure builder, fill model
├── data_feeds/
│   ├── base.py              # provider ABCs
│   ├── factory.py           # config → providers (+ per-cycle fundamentals cache)
│   ├── synthetic.py         # deterministic offline market (NOT real data)
│   ├── tradier.py           # quotes, history, chains, WebSocket stream
│   └── finnhub.py           # fundamentals, earnings calendar, company news
├── execution/
│   ├── base.py              # Broker ABC + strategy-level position ledger
│   ├── paper.py             # local simulator (default)
│   └── remote.py            # Alpaca paper (mleg) / Tradier sandbox (multileg)
├── llm/claude.py            # optional headline classifier (structured output)
├── storage/audit.py         # SQLite audit trail + IV history
└── tests/                   # 40 tests: math, agents, LLM stub, end-to-end
```

## 3. Quick start

```bash
pip install -r requirements.txt
```

```bash
python main.py --no-submit          # plan only
```

```bash
python main.py                      # plan + simulated paper fills
```

```bash
python main.py --live               # stream, re-evaluate on >1% moves, monitor exits (Ctrl-C to stop)
```

```bash
python -m pytest
```

Useful flags: `--tickers AAPL NVDA`, `--json` (machine-readable `TradePlan`), `--log-level INFO`.

### Plugging in real providers

Set the env vars, then switch `providers:` in `config.yaml`:

| Component | Setting | Env vars |
|---|---|---|
| Market data | `market_data: tradier` | `TRADIER_API_KEY` |
| Fundamentals / news | `fundamentals: finnhub`, `news: finnhub` | `FINNHUB_API_KEY` |
| Broker | `broker: alpaca_paper` | `ALPACA_API_KEY_ID`, `ALPACA_API_SECRET_KEY` |
| Broker | `broker: tradier_sandbox` | `TRADIER_API_KEY`, `TRADIER_ACCOUNT_ID` |
| LLM classifier | `llm.enabled: true` | `ANTHROPIC_API_KEY` |

To add Polygon, IBKR, NewsAPI, etc., implement the ABC in `data_feeds/base.py` (or
`execution/base.py`) and add a branch in `data_feeds/factory.py` / `main.build_broker`.
The remote brokers refuse non-paper endpoints. `mode: live` additionally needs
`OPTIONS_COMMITTEE_ALLOW_LIVE=I_UNDERSTAND_THE_RISK`, and there is deliberately no live-money
broker adapter.

## 4. How each number is produced

| Quantity | Method (`quant/options_math.py`) |
|---|---|
| IV | Re-solved from each contract's **mid** with Brent's method. Vendor IV is ignored. Quotes that violate no-arb bounds return `None` and are rejected. |
| European price / Greeks | Closed-form BSM with continuous dividend yield. θ per calendar day, ν per vol point, ρ per 1%. |
| American value | Crank–Nicolson in log-price, Rannacher start-up, early-exercise projection. Cross-checked against a 2000-step CRR tree in tests (±$0.01). |
| HV / IV Rank / IV Pct | Close-to-close HV30. IVR/IVP use vendor ATM-IV history, else the system's own stored daily ATM IV, else an HV-based proxy. Each output is labelled with its `iv_history_source`. |
| Forecast vol | `w·HV30 + (1−w)·ATM IV` (`quant.forecast_hv_weight`). This is the only "view" in the math. |
| Breakevens, max P/L | Exact, because expiry P&L is piecewise linear in S. |
| PoP | Exact lognormal probability of every profitable interval. Reported both market-implied (IV, μ=r) and under forecast vol. |
| EV | Closed-form E[payoff] per leg under forecast vol, discounted, minus entry cost **including modelled slippage** (`slippage_frac_of_half_spread`). At fair price under IV, EV = 0 (tested). So any positive EV comes *only* from forecast vol ≠ IV, net of costs. |
| Kelly | `f* = p − (1−p)/b`, where p = forecast PoP and b = E[win]/E[loss] from quadrature. Then × `kelly_fraction`, capped at `max_risk_per_trade_pct`. |

Liquidity filter (every leg): spread ≤ 5% of mid, OI ≥ 500, volume ≥ 100.

## 5. Consensus scoring

Every factor is in [-1, 1] and multiplied by the trade's direction (+1 bullish, −1 bearish):

* **fundamental**: the agent's `directional_bias`
* **sentiment**: `effective_signal = polarity × confidence`, where confidence is the probabilistic-OR of freshness × impact. Set to 0 if stale.
* **quant_edge**: `2·quant_score − 1`, where quant_score blends `tanh(EV/risk)`, PoP and a spread penalty
* **volatility**: cheapness of IV vs. forecast vol plus low IV rank. The sign flips for credit spreads.

Conflict rules (all in `scoring.conflict`):
* A fresh, high-impact headline makes the fundamental weight move to sentiment, and trades against that headline become ineligible.
* Otherwise, if both signals are meaningful and opposed, a disagreement penalty is applied.
* Earnings-before-expiry and imminent macro events are flagged here. Risk enforces the policy and size haircut.

## 6. Audit trail

`data/audit.db` tables: `runs`, `agent_outputs` (every agent's full JSON including its
reasoning bullets and latency), `scored_candidates`, `risk_decisions`, `orders`, `iv_history`.
Example: why was a ticker vetoed?

```bash
sqlite3 data/audit.db "SELECT ticker, veto_reasons, json_extract(payload,'$.meta.reasoning') FROM risk_decisions WHERE verdict='VETOED' ORDER BY rowid DESC LIMIT 5"
```

## 7. Known limitations / next steps

* **No backtest yet.** The audit DB records the inputs a replay needs, but no replay harness exists. Validate EV calibration (predicted vs. realised P&L) before acting on it.
* Forecast vol is a simple HV/IV blend with a flat smile (leg IVs are averaged for market PoP). A GARCH/HAR forecast and a smile-consistent PoP would be the first upgrades.
* The paper broker fills instantly at the limit price. Remote paper brokers record the position on *acceptance*, not fill, so reconcile against broker fills before scaling up.
* Sentiment defaults to a keyword lexicon. Enabling the Claude classifier (`llm.enabled`) gives better catalyst labels but costs money per cycle. It only labels text and never touches the math.
* Exits are checked against mid-marks on the `monitor_every_s` cadence, not tick-by-tick.
