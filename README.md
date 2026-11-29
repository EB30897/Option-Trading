# Options Committee

A modular, asyncio-based, **paper-first** options trading system in which five narrow agents
exchange strict Pydantic/JSON contracts to find, validate, size and rank the day's
highest-conviction trades on liquid large-cap names.

> **Read this first.** This is research and paper-trading software. It ships with a
> *synthetic* market so it runs offline. It includes a backtest/calibration harness
> (section 6), but so far that harness has only been run on synthetic data, where it
> finds the forecast does **not** beat market-implied probabilities. Model edge (EV) is
> only as good as the volatility forecast behind it. The real vendor and broker adapters
> were written to the vendors' documented APIs but have **not** been run against live
> accounts. Test each one with 1-lot paper orders before you trust it.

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
│   ├── schemas.py           # every inter-agent JSON contract + CommitteeState blackboard
│   └── clock.py             # injectable clock: live, or frozen for point-in-time backtests
├── agents/
│   ├── base.py              # timeout + error isolation + audit metadata
│   ├── fundamental.py       # Agent 1
│   ├── sentiment.py         # Agent 2 (lexicon + optional, cost-capped LLM)
│   ├── lexicon.py           # phrase-aware headline polarity + catalyst rules
│   ├── quant_agent.py       # Agent 3
│   ├── risk.py              # Agent 4 (veto, sizing, exits)
│   └── orchestrator.py      # Agent 5 (scoring, conflicts, plan)
├── quant/
│   ├── options_math.py      # BSM, Greeks, IV, CN-FDM American, CRR, HV, IVR, PoP, EV, Kelly
│   ├── vol_forecast.py      # HAR-RV, GARCH(1,1), ensemble, shrinkage to IV
│   ├── smile.py             # smile fit + the terminal distribution it implies
│   └── strategies.py        # liquidity filter, structure builder, entry-price model
├── backtest/
│   ├── __main__.py          # `python -m backtest walkforward | replay`
│   ├── historical.py        # point-in-time market over a fixed history
│   ├── walkforward.py       # frozen-clock simulation of the Quant agent
│   ├── replay.py            # settle past audit-DB candidates at real expiry closes
│   └── calibration.py       # settlement, Brier skill, reliability, EV error with cluster CIs
├── data_feeds/
│   ├── base.py              # provider ABCs
│   ├── factory.py           # config → providers (+ per-cycle fundamentals cache)
│   ├── model_chain.py       # parametric chain model (synthetic market + backtests)
│   ├── synthetic.py         # deterministic offline market (NOT real data)
│   ├── tradier.py           # quotes, history, chains, WebSocket stream
│   └── finnhub.py           # fundamentals, earnings calendar, company news
├── execution/
│   ├── base.py              # Broker ABC, ledger, pending orders, sync, reconciliation
│   ├── pricing.py           # mid / natural net prices from leg quotes
│   ├── paper.py             # local simulator with a fill model (default)
│   ├── remote.py            # Alpaca paper (mleg) / Tradier sandbox (multileg)
│   └── exit_monitor.py      # tick-level exit rules with staleness + debounce
├── llm/claude.py            # optional headline classifier: cache, batching, budget
├── storage/audit.py         # SQLite audit trail, IV history, outcomes, LLM cache/usage
└── tests/                   # 70 tests incl. lexicon benchmark (tests/data/headlines.tsv)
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
python -m backtest walkforward --tickers AAPL MSFT NVDA --days 600 --step 5 --top 3
```

```bash
python -m backtest replay --scope approved   # once some audited candidates have expired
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
| Forecast vol | Horizon-specific: the average variance over each expiry's remaining trading days from HAR-RV (Garman–Klass daily variance) and GARCH(1,1), averaged in variance, then shrunk toward ATM IV (`quant.forecast.shrink_to_iv`, default 30%). Falls back to the HV/IV blend when history is short, and says so. This is the only "view" in the math. |
| Smile | Implied variance quadratic in log-forward-moneyness, weighted LS on OTM quotes within ±2.5 ATM s.d.; flat extrapolation beyond. |
| Breakevens, max P/L | Exact, because expiry P&L is piecewise linear in S. |
| PoP | Exact probability of every profitable interval. **Market-implied** PoP uses the smile-implied (risk-neutral) distribution (Breeden–Litzenberger, monotone-enforced CDF). **Forecast** PoP uses a lognormal at the horizon forecast vol by default (`smile.forecast_shape: flat`). Borrowing the market smile's shape for the forecast imports its skew premium and was overconfident in walk-forward tests (section 6). Flat fallback if a chain is too sparse to fit; each candidate records `pop_model`. |
| EV | E[payoff] under the forecast distribution, discounted, minus entry cost **including modelled slippage**. Any positive EV comes from the forecast disagreeing with market prices (level *and*, with a flat forecast, the smile's skew premium), net of costs. |
| Kelly | `f* = p − (1−p)/b`, where p = forecast PoP and b = E[win]/E[loss] from quantiles of the same forecast distribution. Then × `kelly_fraction`, capped at `max_risk_per_trade_pct`. |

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

## 6. Backtesting and EV calibration

Two harnesses answer the same question: *are the committee's PoP and EV predictions calibrated?*

* **Walk-forward** (`python -m backtest walkforward`). On every `--step`-th session, the clock
  (`core/clock.py`) is frozen at that day's close. The **unchanged production Quant agent** runs
  against a point-in-time market (`backtest/historical.py`) that hides every later bar. Its top
  candidates are settled at their expiry close. Daily bars come from the configured provider
  (synthetic by default; Tradier serves real history). Options come from the parametric chain
  model, because historical chains are a paid dataset; subclass `HistoricalModelMarket` to plug
  an archive in. Without IV history, IV is modelled as `HV20 × vrp`, and the report says so.
  Fundamentals and news have no point-in-time history, so this tests the math and the vol
  forecast, not the full committee.
* **Replay** (`python -m backtest replay --scope approved|executed|all`). Settles every audited
  candidate whose expiry has passed, at the real closing price, de-duplicating repeated
  live-loop scorings. Results are stored in the `outcomes` table.

The report (`backtest/calibration.py`) gives:
* Brier score of forecast PoP vs **market-implied PoP**: positive skill means the forecast adds information.
* PoP reliability buckets.
* Mean predicted vs realised P&L per unit, with a 95% CI from a **cluster bootstrap by decision
  date**. Same-day trades share one market path, so naive CIs would be far too tight.
* The slope of realised P&L on predicted EV (ideal 1.0), and a per-strategy breakdown.

Everything is hold-to-expiry, because that is what EV and PoP predict.

**What it has found so far (synthetic market only).** 6 tickers × 86 decision dates, top 3
candidates each, about 1,500 settled outcomes per configuration:

| forecast | forecast distribution | EV error/unit (95% CI) | top PoP bucket (pred → real) |
|---|---|---|---|
| HV/IV blend | flat | −$0 (−39..+42) | 90% → 100% (n=12) |
| HAR+GARCH ensemble | flat (**default**) | −$13 (−73..+49) | 91% → 100% (n=7) |
| HAR+GARCH ensemble | market smile shape | **−$134 (−212..−55)** | **95% → 71% (n=237)** |
| HV/IV blend | market smile shape | −$42 (−89..+11) | 94% → 75% (n=274) |

* Using the risk-neutral smile *shape* for the forecast made short call spreads look far safer
  than they were (downside skew thins the priced upside tail). The default therefore keeps the
  smile for market-implied PoP only.
* No forecaster beats market-implied PoP by a meaningful margin (Brier skill within ±1.5%), and
  the ensemble and the blend are statistically indistinguishable here. On this synthetic market,
  IV is itself built from trailing HV, which favours the blend. Re-run on real history before
  choosing.

## 7. Execution, fills and reconciliation

* **Positions open only on a confirmed fill.** An accepted-but-unfilled order becomes a
  pending order. Every monitor pass calls `broker.sync()`, which applies fills at the
  broker-reported price, drops cancelled/rejected orders, and expires day orders. Exits go
  through the same lifecycle: the position sits in `closing` until the exit fills, and goes
  back to `open` if the exit dies.
* **Paper fill model** (`execution/paper.py`): marketable limits fill at the *natural* price
  (buy at ask, sell at bid). Limits between mid and natural fill with a probability that
  rises from `fill_prob_at_mid` to 1. Limits through the mid never fill. Commissions
  (`commission_per_contract`, `fee_per_order`) are charged and included in realised P&L.
* **Reconciliation** (`broker.reconcile()`): the ledger's expected signed quantity per OCC
  symbol is compared with the broker's positions (Alpaca `/v2/positions`, Tradier
  `/accounts/{id}/positions`). Mismatches are logged, written to the `events` table and flagged
  on the position (`reconcile_issue`). They are never auto-corrected. Legs of working orders are
  excluded so in-flight fills aren't false alarms.

## 8. Exits

In `--live` mode the stream subscribes to the watchlist **plus every leg of every open position**,
and re-subscribes when positions change. Each option or underlying quote re-evaluates the
positions it touches (`execution/exit_monitor.py`):

* Stops arm on the **mid** mark (`stop_trigger`), so a wide spread alone can't stop you out.
  Take-profits arm on the **natural** price (`target_trigger`), so a "hit" is one you can actually
  execute.
* A trigger must persist for `confirm_ticks` consecutive evaluations, and legs whose quote is
  older than `max_quote_age_s` produce no decision either way.
* Exits are sent as marketable limits at the natural price.
* The `monitor_every_s` snapshot pass stays on as a fallback (stream gaps, restarts) and is where
  fills are synced and the book is reconciled.

## 9. Sentiment and LLM cost controls

The default lexicon (`agents/lexicon.py`) scores phrases before words. "cuts price target",
"beats estimates" and "wins dismissal of lawsuit" are handled as units, and negators flip a
following phrase. Catalyst rules are ordered most-specific first. On the bundled labelled set
(`tests/data/headlines.tsv`, 65 headlines) it scores 100% polarity / 97% catalyst, against 57% /
79% for the original word-list version. That set was written alongside the rules, so treat it
as a regression check, not an accuracy estimate. Measure on your own labelled news.

With `llm.enabled: true`, Claude labels headlines under these controls:
* **Ambiguous-only mode** (default): only headlines the lexicon is unsure about are sent.
* **Per-headline cache** in SQLite: a headline is never paid for twice.
* **Batching**: one request for all tickers in a cycle.
* **Daily caps**: requests, headlines, and estimated USD. Over a cap, the agent uses cached
  labels plus the lexicon and records why.
* **Usage ledger** (`llm_usage` table): tokens and estimated cost per request.

## 10. Audit trail

`data/audit.db` tables: `runs`, `agent_outputs` (every agent's full JSON including its
reasoning bullets and latency), `scored_candidates`, `risk_decisions`, `orders`, `iv_history`,
`outcomes` (settled backtest/replay results), `events` (reconciliation issues), `llm_labels`,
`llm_usage`.
Example: why was a ticker vetoed?

```bash
sqlite3 data/audit.db "SELECT ticker, veto_reasons, json_extract(payload,'$.meta.reasoning') FROM risk_decisions WHERE verdict='VETOED' ORDER BY rowid DESC LIMIT 5"
```

## 11. Known limitations / next steps

* **Calibration needs real data.** The harnesses exist, but the only results so far are on the
  synthetic market (see below). Run `walkforward` on real history and `replay` on your own
  audit trail before trusting any EV. Walk-forward options are *modelled*, so it validates the
  vol forecast and math, not real-world option prices. A historical chain archive would close
  that gap.
* Walk-forward and replay settle at expiry. They don't yet simulate the managed exits
  (stops/targets), which need an option-price path.
* The vol forecasters are fitted per cycle on daily data. Intraday realised variance (5-min
  returns) would sharpen HAR noticeably if you have it.
* The paper fill model is a heuristic (no queue position, no partial fills). Remote fills are
  real, but their order-status/position field mappings haven't been run against live accounts.
* Exits act on streamed quotes but are still day-limit orders. There's no repricing loop for an
  exit that doesn't fill (the snapshot pass retries after expiry), and no handling for halts or
  early assignment.
