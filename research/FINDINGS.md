# Research findings

_Generated 2026-11-29 01:06 UTC by `python -m research report`. Research DB rows: {'series': 34830, 'bars': 0, 'surface': 0, 'headlines': 0, 'events': 249}._

All index results use free FRED data (VIX, VIX3M, S&P 500 close). Overlapping 21-day windows use Newey-West standard errors (lag 21). Conditional contrasts are Holm-adjusted. Index results do not automatically carry over to single stocks.

## 1. Variance risk premium (S&P 500)

2016-11-28 to 2026-10-27, n = 2492 days. VIX averaged **18.68** vs **15.1** subsequent 21-day realised vol: a premium of **3.58 vol pts** (median 4.65), positive on **83.7%** of days, Newey-West t = 5.62.

Tail: 5th percentile -7.2 pts, 1st percentile -30.0 pts. Worst episodes (pts): {'2020-02': -72.0, '2020-03': -61.4, '2025-03': -31.1, '2025-04': -26.4, '2018-12': -15.4}.

| from | to | mean_vrp_pts | hit_rate | t_nw |
|---|---|---|---|---|
| 2016-11-28 | 2021-11-08 | 3.69 | 0.841 | 3.21 |
| 2021-11-09 | 2026-10-27 | 3.46 | 0.832 | 6.33 |

## 2. Does the premium depend on the regime?

**By VIX/VIX3M term structure**

| bucket | n | mean_vrp_pts | median_vrp_pts | hit_rate | p5_vrp_pts | t_nw |
|---|---|---|---|---|---|---|
| <0.85 | 805 | 3.53 | 4.09 | 0.867 | -4.86 | 7.17 |
| 0.85-0.95 | 1164 | 3.62 | 4.74 | 0.844 | -6.66 | 5.09 |
| 0.95-1.00 | 316 | 3.96 | 5.91 | 0.766 | -8.8 | 4.02 |
| >1.00 (backwardation) | 186 | 2.64 | 7.28 | 0.763 | -50.76 | 0.65 |

**By VIX level (quintiles)**

| bucket | n | mean_vrp_pts | median_vrp_pts | hit_rate | p5_vrp_pts | t_nw |
|---|---|---|---|---|---|---|
| (0.0904, 0.133] | 496 | 2.35 | 3.68 | 0.831 | -8.64 | 3.51 |
| (0.133, 0.16] | 496 | 2.22 | 4.02 | 0.851 | -6.89 | 1.9 |
| (0.16, 0.186] | 492 | 3.77 | 4.92 | 0.862 | -5.01 | 7.02 |
| (0.186, 0.23] | 496 | 3.91 | 5.3 | 0.808 | -8.78 | 3.99 |
| (0.23, 0.827] | 491 | 5.58 | 7.36 | 0.825 | -5.7 | 3.3 |

**By IV minus trailing 21-day RV (quintiles)**

| bucket | n | mean_vrp_pts | median_vrp_pts | hit_rate | p5_vrp_pts | t_nw |
|---|---|---|---|---|---|---|
| (-0.504, 0.0131] | 495 | 3.34 | 4.85 | 0.782 | -7.95 | 3.12 |
| (0.0131, 0.0324] | 494 | 2.61 | 4.24 | 0.868 | -7.67 | 2.86 |
| (0.0324, 0.05] | 494 | 3.06 | 4.09 | 0.85 | -6.37 | 4.66 |
| (0.05, 0.0701] | 494 | 3.3 | 4.22 | 0.794 | -8.1 | 4.31 |
| (0.0701, 0.227] | 494 | 5.5 | 6.32 | 0.883 | -5.06 | 6.44 |

**Pre-specified contrasts** (difference A minus B)

| contrast | n_a | n_b | diff_mean_vrp_pts | diff_hit_rate | t_nw | p_holm |
|---|---|---|---|---|---|---|
| backwardation_vs_contango | 186 | 2285 | -1.0 | -0.078 | -0.27 | 1.0 |
| vix_top_vs_bottom_quintile | 495 | 496 | 3.22 | -0.006 | 1.8 | 0.2177 |
| gap_top_vs_bottom_quintile | 495 | 495 | 2.16 | 0.101 | 2.07 | 0.1553 |
| gap_negative_vs_positive | 334 | 2137 | 0.2 | -0.059 | 0.17 | 1.0 |

## 3. Timing a short-vol position (stylised)

Short a 1-month variance swap struck at VIX, held to maturity; P&L per unit vega notional. Sharpe uses non-overlapping monthly entries, averaged over all 21 start offsets; hit rate counts months in the market only. Thresholds are conventional round numbers (not optimised) but were chosen after an exploratory look at section 2, so this is not a strict pre-registration. Halves: 2016-12 to 2021-11 / 2021-11 to 2026-10.

| rule | time_in_market | sharpe_full | sharpe_1st_half | sharpe_2nd_half | hit_rate | worst_trade | max_dd |
|---|---|---|---|---|---|---|---|
| always | 1.0 | 0.43 | 0.18 | 1.42 | 0.835 | -2.522 | -1.626 |
| contango_only (VIX/VIX3M <= 1) | 0.925 | 1.01 | 0.78 | 1.73 | 0.841 | -2.522 | -1.066 |
| rich_only (VIX > trailing RV) | 0.865 | 0.41 | 0.15 | 1.71 | 0.843 | -2.522 | -1.545 |
| contango_and_rich | 0.813 | 0.93 | 0.69 | 2.04 | 0.853 | -2.522 | -1.07 |

## 4. Does high implied vol mean-revert? (IV-rank factor)

VIX 1990-12-28 to 2026-10-28: change over the next 21 days by VIX's percentile within its trailing year. Slope -0.0421 pts per percentile (t = -7.25).

| iv_percentile_bucket | n | mean_fwd_change_pts | frac_lower_after | t_nw |
|---|---|---|---|---|
| 0-20 | 2651 | 1.41 | 0.343 | 7.77 |
| 20-40 | 1576 | 0.62 | 0.529 | 2.53 |
| 40-60 | 1451 | 0.1 | 0.603 | 0.29 |
| 60-80 | 1498 | -0.28 | 0.613 | -0.78 |
| 80-100 | 1878 | -2.41 | 0.698 | -4.99 |

## 5. Single-name studies (collected data)

* **ticker_vrp**: 0 tickers with enough data
* **iv_rank_reversion**: insufficient data (ticker-days with IV rank and forward IV: have 0, need 120). Keep `research collect` running.
* **sentiment_ic**: insufficient data (no headlines collected). Keep `research collect` running.
* **earnings_moves**: insufficient data (earnings events with a pre-event surface snapshot: have 0, need 8). Keep `research collect` running.
