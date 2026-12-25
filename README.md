# Options Committee

A modular, asyncio-based, **paper-first** options trading system in which five narrow agents
exchange strict Pydantic/JSON contracts to find, validate, size and rank the day's
highest-conviction trades on liquid large-cap names.

> **Read this first.** This is research and paper-trading software. It ships with a
> *synthetic* market so it runs offline. It includes a backtest/calibration harness
> (section 6), but so far that harness has only been run on synthetic data, where it
> finds the forecast does **not** beat market-implied probabilities. The index-level research
> (section 11) does use 10 years of real data. Model edge (EV) is
> only as good as the volatility forecast behind it. The real vendor and broker adapters
> were written to the vendors' documented APIs but have **not** been run against live
> accounts. Test each one with 1-lot paper orders before you trust it.

> **Default mode is now stocks** (`asset_class: stocks`): long-only shares in a cash account,
> no margin, no options. See section 18. Pass `--asset-class options` (or set it in
> `config.yaml`) for the original options committee.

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
│   ├── risk.py              # Agent 4 (veto, sizing, exits, vol-regime + filings checks)
│   ├── orchestrator.py      # Agent 5 (scoring, conflicts, plan)
│   └── filings.py           # Agent 6 (SEC 8-K item flags, optional cited RAG brief)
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
├── research/
│   ├── __main__.py          # `python -m research collect | report | status`
│   ├── db.py                # research DB: series, bars, vol surface, headlines, events
│   ├── collect.py           # daily surface snapshot (ATM, 25-delta skew, 30-day CM IV)
│   ├── public_data.py       # FRED: VIX, VIX3M, S&P 500, T-bills
│   ├── stats.py             # Newey-West, Holm, IC, forward/trailing realised vol
│   ├── studies.py           # VRP, regime, timing, IV mean reversion, single-name studies
│   └── FINDINGS.md          # generated report (real data)
├── rag/
│   ├── __main__.py          # `python -m rag ingest | ask | eval | reindex | stats`
│   ├── edgar.py             # SEC EDGAR client + 8-K item taxonomy
│   ├── chunking.py          # structure-aware (Part/Item/sub-heading) chunking
│   ├── store.py             # SQLite FTS5 (BM25) + vector store
│   ├── embed.py             # hashing (offline) / Voyage embeddings
│   ├── query.py             # synonym expansion, optional Claude query rewriting
│   ├── retrieve.py          # hybrid RRF retrieval, near-duplicate suppression
│   ├── answer.py            # cited answers (search_result blocks), extractive fallback
│   ├── evaluate.py          # recall@k / MRR per retrieval mode
│   └── eval/                # dev + held-out question sets on real filings
├── llm/claude.py            # optional headline classifier: cache, batching, budget
├── storage/audit.py         # SQLite audit trail, IV history, outcomes, LLM cache/usage
├── scripts/check.sh         # full verification (lint, types, tests, CLI smoke)
└── tests/                   # 106 tests incl. CLI smoke, live-source checks, fixture filings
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
python -m research collect --public --edgar && python -m research report --out research/FINDINGS.md
```

```bash
python -m rag ingest --tickers AAPL NVDA JPM --limit 2
```

```bash
python -m rag ask "What are Apple's main supply-chain risks?" --ticker AAPL --show-chunks
```

```bash
scripts/check.sh              # lint + strict mypy + unit tests + CLI smoke tests (add --network, --all-pythons)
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

## 11. Research database and findings

`python -m research` builds the dataset that edge research needs:
* **Free public series**: VIX, VIX3M, S&P 500, T-bills from FRED.
* **Your own daily vol-surface history per ticker**: ATM IV per expiry, 25-delta put/call IV, risk
  reversal, butterfly, and a 30-day constant-maturity IV. This is normally paid data.
* **Scored headlines, earnings dates, and SEC 8-K item codes.**

Schedule `python -m research collect --market --public --edgar` once per trading day after the
close, pointed at a real market-data provider. Synthetic collections are routed to
`data/research_synthetic.db` automatically, so they never contaminate the real dataset.
`python -m research report` regenerates [`research/FINDINGS.md`](research/FINDINGS.md).

**What 10 years of real S&P 500 data say** (Dec 2016 to Oct 2026; Newey-West t-stats for the
overlapping windows):

1. **The variance risk premium is large and stable.** VIX exceeded subsequent 21-day realised vol
   by 3.6 vol points on average, on 84% of days (t = 5.6), and the premium is nearly identical in
   both halves of the sample. This is the edge the bot's credit spreads harvest.
2. **It comes with a brutal tail.** 1st percentile −30 points, worst −72 (Feb 2020). Every timing
   rule tested had the same worst trade, entered in calm contango just before COVID. Defined-risk
   structures and the 2% cap, not timing, are the real protection.
3. **Most intuitive conditioning does not survive scrutiny.** None of four pre-specified contrasts
   (backwardation, VIX level, IV-RV gap) is significant after Holm correction.
4. **One timing rule held up in both halves.** Standing aside from short vol when VIX > VIX3M
   (backwardation) lifted the stylised Sharpe from 0.43 to 1.01 (0.18 → 0.78 and 1.42 → 1.73 by
   half) and cut drawdown by a third, while staying in the market 92.5% of the time. The "IV rich
   vs trailing RV" filter added nothing. **Acted on:** the Risk Manager now vetoes new credit
   spreads when VIX/VIX3M > 1 (`risk.regime`).
5. **High implied vol mean-reverts** (VIX since 1990). In the top fifth of its 1-year range VIX fell
   2.4 points over the next month, 70% of the time (t = −7). This supports the existing
   "high IV rank favours selling premium" factor.

The caveats are in the report: these are index results; single-stock VRP is typically weaker and
must be measured with the collector; the timing thresholds were chosen after an exploratory
look, so they need confirming on unseen data.

## 12. RAG over SEC filings

`python -m rag` builds a retrieval-augmented question-answering system over filings:

* **Ingest** (`rag/edgar.py`, `rag/chunking.py`). 10-K / 10-Q / 8-K primary documents come from
  EDGAR. Chunking is **structure-aware**: chunks never cross a Part/Item boundary, and short
  title-like lines become sub-section headings (important for "integrated" filers like JPM). Each
  chunk is indexed with a contextual header such as
  `AAPL 10-K filed 2026-11-03 > Part I > Item 1A. Risk Factors > Macroeconomic and Industry Risks`.
* **Store** (`rag/store.py`): one SQLite file holding an FTS5 BM25 index and embeddings
  (brute-force cosine; swap in FAISS/Chroma behind the same interface at scale).
* **Retrieve** (`rag/retrieve.py`): BM25 + dense, fused with Reciprocal Rank Fusion over several
  query variants. Near-duplicate passages repeated across successive filings are collapsed to the
  newest copy, with a per-document cap.
* **Vocabulary gap** (`rag/query.py`): a finance synonym expander ("buy back" → "repurchased"),
  plus optional Claude rewriting of the question into filing language.
* **Answer** (`rag/answer.py`): retrieved chunks go to Claude as `search_result` blocks with
  citations enabled. Each claim comes back tied to the exact chunk and quote, and
  `verify_citations` checks every quote mechanically. Without an API key, an extractive cited
  answer is returned, which can't hallucinate.
* **Embeddings**: the default `hashing` embedder is offline and *lexical*. For semantic matching
  set `rag.embedder: voyage` (`voyage-finance-2`, needs `VOYAGE_API_KEY` and network access to
  api.voyageai.com; not exercised here), then run `python -m rag reindex`.

**Retrieval quality** on real AAPL / NVDA / JPM filings (17 recent filings, ~3,500 chunks).
Questions were deliberately paraphrased away from the filings' wording:

| set | config | BM25 R@5 | dense R@5 | hybrid R@5 | hybrid MRR |
|---|---|---|---|---|---|
| dev (17 q, used for tuning) | baseline | 0.59 | 0.53 | 0.59 | 0.48 |
| dev | + de-dup + synonym expansion | 0.71 | 0.71 | 0.71 | 0.55 |
| held-out (12 q, written after freezing) | baseline | 0.75 | 0.67 | 0.83 | 0.66 |
| held-out | + de-dup + synonym expansion | 0.83 | 0.67 | **1.00** | 0.72 |

Hybrid beats either ranker alone. The remaining dev misses are genuine vocabulary gaps that a
semantic embedder or LLM rewriting should close. n is small: re-run `python -m rag eval` on your own
questions.

## 13. Filings agent (Agent 6)

8-K item codes are a free, authoritative, structured event feed. Companies must file within four
business days of a restatement, bankruptcy, delisting notice, auditor change and similar events,
which are binary gap risks that no vol model prices. The Filings agent pulls each ticker's recent
8-Ks (`filings.lookback_days`) and classifies items:
* **red** items veto new trades: 1.03 bankruptcy, 1.05 material cyber incident, 2.04 accelerated
  obligation, 3.01 delisting notice, 4.02 non-reliance on financials.
* **amber** items cut size by `amber_size_haircut`: e.g. 4.01 auditor change, 2.06 impairment,
  5.02 officer departure, 1.01 material agreement.

`filings.brief: true` also attaches a cited RAG summary of recent filings to each report, for the
audit trail. EDGAR asks automated clients to identify themselves: set
`SEC_USER_AGENT="Your Name you@example.com"`.

## 14. Testing and CI

* `scripts/check.sh` runs everything a change must pass:
  - ruff;
  - `mypy --strict`;
  - the unit tests;
  - **CLI smoke tests** (`tests/test_cli_smoke.py`), which run `main.py`, `python -m backtest`,
    `python -m research` and `python -m rag` end to end in a throwaway directory, offline.
* `--network` adds live checks against FRED and SEC EDGAR (`tests/test_network.py`). They catch
  upstream format or policy changes.
* `--all-pythons` repeats the suite on 3.11 / 3.12 / 3.13 in fresh virtualenvs that contain only the
  declared requirements.
* **GitHub Actions** (`.github/workflows/ci.yml`) runs the offline checks on 3.11–3.13 on every push
  and pull request. It runs the live-source checks every weekday after the US close; add an
  `SEC_USER_AGENT` repository secret for those.
* Tests never call paid APIs: the Claude paths use stubbed clients, and the smoke tests strip
  `ANTHROPIC_API_KEY`.

## 15. Run reports and the daily plan

* `python main.py --no-submit --html report.html` writes the run as a self-contained web page:
  trades with legs, sizing, stops, targets and EV, what each agent saw per ticker, 8-K flags, vetoes
  and committee notes. It works in light and dark mode and on phones, and loads nothing external.
  `--markdown summary.md` writes a short summary.
* **Daily plan workflow** (`.github/workflows/daily-plan.yml`): manual only since 2026-12-25, because
  the committee still runs on simulated prices. The daily job on real prices is the paper record
  (section 19). To run the plan: **Actions** tab, **Daily plan**, **Run workflow**. The summary appears
  on the run's page, with the full HTML report attached for 30 days.
* It stays private: only people with access to this repo can see the runs. GitHub Pages is not
  used, because on private repos it either isn't available or publishes publicly.
* Add `TRADIER_API_KEY` / `FINNHUB_API_KEY` as repository secrets and switch `providers` in
  `config/config.yaml` to make the daily plan use real data.

## 16. Connecting a paper account (Tradier sandbox)

1. Create a free Tradier developer account; from its API-access page copy the **sandbox token** and
   the **sandbox account number**.
2. Copy `.env.example` to `.env` (git-ignored) and fill in `TRADIER_API_KEY` and `TRADIER_ACCOUNT_ID`
   (and optionally `FINNHUB_API_KEY`, `SEC_USER_AGENT`). Every command loads it automatically.
3. In `config/config.yaml` set `providers.market_data: tradier` and `providers.broker: tradier_sandbox`
   (keep `tradier.base_url: https://sandbox.tradier.com/v1`).
4. Run `python check_setup.py`. It checks every connection read-only (quote, option chain, price history,
   account balance) and explains each failure.
5. Then `python main.py --live --no-submit` to watch, or without `--no-submit` to paper trade.

Sandbox quotes are about 15 minutes delayed and sandbox keys cannot stream. Live mode detects that and
falls back to checking positions every `live.monitor_every_s` seconds.

## 17. Known limitations / next steps

* **Stock mode has no demonstrated edge.** It lagged buy & hold on two real indices. On real S&P 500
  stocks (2014-2018) it was ahead, but by an amount luck could explain (section 19).

* **Calibration needs real data.** The harnesses exist, but the only results so far are on the
  synthetic market (see below). Run `walkforward` on real history and `replay` on your own
  audit trail before trusting any EV. Walk-forward options are *modelled*, so it validates the
  vol forecast and math, not real-world option prices. A historical chain archive would close
  that gap.
* Walk-forward and replay settle at expiry. They don't yet simulate the managed exits
  (stops/targets), which need an option-price path.
* The vol forecasters are fitted per cycle on daily data. Intraday realised variance (5-min
  returns) would sharpen HAR noticeably if you have it.
* The single-name research studies need weeks of daily collection on a **real** data feed before
  they produce results. Index findings may not carry over to single stocks.
* RAG retrieval was measured on 29 questions over 3 companies; the offline embedder is lexical.
  The LLM answer and rewriting paths are tested only against a stubbed client here (no API key).
* The paper fill model is a heuristic (no queue position, no partial fills). Remote fills are
  real, but their order-status/position field mappings haven't been run against live accounts.
* Exits act on streamed quotes but are still day-limit orders. There's no repricing loop for an
  exit that doesn't fill (the snapshot pass retries after expiry), and no handling for halts or
  early assignment.

---

## 18. Stock mode (default)

Built for a plain cash brokerage account: **buys only, no short selling, no margin, no options.**

```bash
python main.py --no-submit                     # stock plan only
```

```bash
python main.py                                 # plan + simulated paper buys/sells (data/stock_ledger.json)
```

```bash
python main.py --live                          # re-evaluate and watch stops (Ctrl-C to stop)
```

```bash
python -m equity.backtest --spx                # rules vs buy & hold on real S&P 500 closes (FRED)
```

**The agents.** Fundamentals, News/Sentiment and Filings are the same agents as options mode.
The options quant is replaced by a **price-trend agent**
(`equity/agent.py`, `quant/equity_signals.py`). It requires:
* close above the 200-day average and the 50-day above the 200-day;
* positive 12-1 month momentum (the last month is skipped).

From Wilder's 14-day ATR it sets:
* a stop-loss at 2.5 ATR below entry;
* a profit target at 3R;
* a trailing stop at 3 ATR below the highest close, which only ever moves up.

**The chief and the risk manager.**
* Composite score weights: 45% trend, 20% fundamentals, 20% news, 15% volatility.
* The risk manager (`equity/risk.py`) vetoes a buy when:
  * the stock is already held;
  * the 8-position limit is reached;
  * earnings are within 5 days (or the date is unknown);
  * there is a red-flag 8-K. An amber 8-K halves the size instead.
* It halts all new buys when VIX ≥ 35 or the day's drawdown limit is hit.

**Sizing (cash only).** The share count is the smallest of these limits:
* the stop distance risks 1% of equity;
* the position is at most 20% of equity;
* the cost fits in cash after a 5% reserve.

The paper broker rejects a buy instead of borrowing, and never chases the price above the limit.
Exits fire on:
* the stop or trailing stop;
* the target;
* a 60-day time stop.

All of these numbers are in `config.yaml` under `stocks:`.

**Backtest (`equity/backtest.py`).**
* No look-ahead: signals use closes up to day *t*, and entries fill at the *t+1* open.
* A gap through a stop exits at the open.
* It uses the same sizing and exit code as live trading.
* It is compared against equal-weight buy & hold.

Results on **real S&P 500 closes, Nov 2017 – Nov 2026** ($10k start):

| Variant | CAGR | Sharpe | Max DD | Trades |
|---|---|---|---|---|
| Default (2.5 ATR stop, 3 ATR trail, 3R target, 60-day time stop) | +1.8% | 0.31 | −11.2% | 137 |
| Wider stops (5 / 6 ATR, 3R target) | +1.1% | 0.34 | −7.2% | – |
| No profit target | +2.8% | 0.45 | −10.6% | – |
| Pure trend-following (5 / 6 ATR, no target, no time stop) | +1.0% | 0.36 | −8.5% | – |
| **Buy & hold** | **+11.8%** | **0.68** | −33.9% | 1 |

What the table shows:
* Every variant lagged buy & hold, and also had a lower Sharpe.
* The rules cut drawdowns, mostly because they were invested only about 40% of the time.

Limits of this backtest:
* The data is closes only (no intraday highs or lows), so stop exits are approximate.
* It covers a single index, not a portfolio of stocks.
* All four variants were tried on the same data.

**Treat stock mode as a disciplined screener and risk-control layer, not a proven alpha source.**

---

## 19. Simulator and paper record

Both are paper only: neither can reach a broker. They share one day-by-day engine
(`equity/engine.py`), so the live test and the historical test follow identical rules.

```bash
python -m equity.simulator --both --html data/simulation.html
```

```bash
python -m equity.paper_record --html data/paper.html
```

### Simulator (`equity/simulator.py`)

It compares the method with holding everything, with a "lazy mix" (same average amount invested, rest
in cash), and with random stock picks under the same exits. It also checks sensitivity to the start day
and to costs, and resamples the period to show a range of outcomes. Results with the default rules,
$1 per order and 0.05% slippage:

| Test (real prices) | The method | Holding | Lazy mix | Worst drop: method / holding |
|---|---|---|---|---|
| S&P 500 stocks, Feb 2014 to Feb 2018 | +13.4%/yr | +9.7%/yr | +8.7%/yr | -8.6% / -17.4% |
| Nasdaq Composite, Feb 1972 to Dec 2026 | +2.8%/yr | +10.2%/yr | +3.7%/yr | -14.6% / -77.9% |

* **The stock result is encouraging, not proof.** Its t-statistic is 0.6 (about 2 is the usual minimum).
  Starting on 15 other days moved the yearly lead between -0.8 and +6.0 points.
* **Currency conversion can erase it.** At 0.25% on every buy and sell the +13.4% becomes +9.6%.
* **The picks did better than random ones** (+4.8% a year in the middle random run), while random picks
  lagged holding. That suggests the ranking helps and the frequent exits cost money.
* **As a market-timing rule it fails**: on an index it trailed even the lazy mix.
* Data limits: 131 of the 636 stocks that were index members are missing from the free dataset, the
  four years had no major crash, and dividends are excluded. Data cleaning is listed in
  `equity/real_data.py`.
* The older `equity.backtest` used to queue signals in ticker order instead of best score first. That is
  fixed; the single-index results in section 18 were not affected.

### Paper record (`equity/paper_record.py`)

Simulated trades on real daily prices for 40 large US stocks, against the SPY index fund with dividends
reinvested. Rules, costs, stock list and pass mark are **frozen when the record starts**.

* **Pass mark:** after at least 126 trading days and 30 closed trades, ahead of SPY after costs
  (including 0.25% currency conversion per trade) with no deeper worst drop. Six months is short, so a
  pass means "keep testing".
* Prices come from Tiingo (free account). Put the key in `.env` as `TIINGO_API_KEY`, and add it as a
  repository secret with the same name for the daily job.
* `.github/workflows/paper-record.yml` updates it on weekdays' closes (runs 02:17 UTC, Tuesday to Saturday)
  and commits the result to the `paper-record` branch. Missed days are caught up. If a held stock's price
  is missing, nothing is recorded until it arrives.
* It tests the price rules only: the fundamentals, news and SEC-filing agents are not part of the record.

### Live monitor (`equity/live.py`)

```bash
python -m equity.live
```

Opens `http://localhost:8765` and keeps running. In US market hours it checks real prices every two
minutes (the page redraws every 10 seconds) and shows the paper account, SPY, the room above each stop,
and a log of stops and targets touched. When the market is closed it waits, then carries on the next day.

* It runs while your computer is on and awake, and only that computer can open the page. If it stops,
  nothing is lost: the record itself is updated from daily prices.
* It uses the official record on GitHub's `paper-record` branch if there is one, otherwise it keeps one in
  `data/paper_record.json`.
* It watches only. Decisions stay once a day after the close, because those are the rules that were tested.
* Prices come from one exchange (IEX), so a high or low can differ slightly from the official daily bar.
  The record always uses the official bar.
