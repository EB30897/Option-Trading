"""Render study results as Markdown (``research/FINDINGS.md``)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def _table(rows: list[dict[str, Any]], cols: list[str]) -> list[str]:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    return out


def render(results: dict[str, dict[str, Any]], data_counts: dict[str, int]) -> str:
    L: list[str] = [
        "# Research findings",
        "",
        f"_Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC} by `python -m research report`. "
        f"Research DB rows: {data_counts}._",
        "",
        "All index results use free FRED data (VIX, VIX3M, S&P 500 close). Overlapping 21-day windows "
        "use Newey-West standard errors (lag 21). Conditional contrasts are Holm-adjusted. "
        "Index results do not automatically carry over to single stocks.",
        "",
    ]
    missing = [k for k in ("vrp", "conditional_vrp", "short_vol_timing", "vix_mean_reversion")
               if results.get(k, {}).get("status") == "insufficient_data"]
    if missing:
        L += ["## Index studies", "",
              f"* insufficient data for {', '.join(missing)}: run `python -m research collect --public` first "
              "(FRED VIX, VIX3M and S&P 500).", ""]

    def ok(key: str) -> dict[str, Any] | None:
        r = results.get(key)
        return r if r and r.get("status") != "insufficient_data" else None

    v = ok("vrp")
    if v:
        L += ["## 1. Variance risk premium (S&P 500)", "",
              f"{v['from']} to {v['to']}, n = {v['n']} days. VIX averaged **{v['mean_vix_pts']}** vs "
              f"**{v['mean_rv_fwd_pts']}** subsequent 21-day realised vol: a premium of **{v['mean_vrp_pts']} vol pts** "
              f"(median {v['median_vrp_pts']}), positive on **{v['hit_rate']:.1%}** of days, Newey-West t = {v['t_nw']}.",
              "",
              f"Tail: 5th percentile {v['p5_vrp_pts']} pts, 1st percentile {v['p1_vrp_pts']} pts. Worst episodes "
              f"(pts): {v['worst_episodes_pts']}.", ""]
        L += _table(v["halves"], ["from", "to", "mean_vrp_pts", "hit_rate", "t_nw"]) + [""]
    c = ok("conditional_vrp")
    if c:
        L += ["## 2. Does the premium depend on the regime?", "", "**By VIX/VIX3M term structure**", ""]
        cols = ["bucket", "n", "mean_vrp_pts", "median_vrp_pts", "hit_rate", "p5_vrp_pts", "t_nw"]
        L += _table(c["by_term_structure"], cols) + ["", "**By VIX level (quintiles)**", ""]
        L += _table(c["by_vix_quintile"], cols) + ["", "**By IV minus trailing 21-day RV (quintiles)**", ""]
        L += _table(c["by_gap_quintile"], cols) + ["", "**Pre-specified contrasts** (difference A minus B)", ""]
        rows = [{"contrast": k, **val} for k, val in c["contrasts"].items()]
        L += _table(rows, ["contrast", "n_a", "n_b", "diff_mean_vrp_pts", "diff_hit_rate", "t_nw", "p_holm"]) + [""]
    t = ok("short_vol_timing")
    if t:
        L += ["## 3. Timing a short-vol position (stylised)", "",
              "Short a 1-month variance swap struck at VIX, held to maturity; P&L per unit vega notional. "
              "Sharpe uses non-overlapping monthly entries, averaged over all 21 start offsets; hit rate counts "
              "months in the market only. Thresholds are conventional round numbers (not optimised) but were chosen "
              "after an exploratory look at section 2, so this is not a strict pre-registration. "
              f"Halves: {t['halves'][0]} / {t['halves'][1]}.", ""]
        rows = []
        for name, r in t["rules"].items():
            rows.append({"rule": name, "time_in_market": r["time_in_market"], "sharpe_full": r["full"].get("sharpe_ann"),
                         "sharpe_1st_half": r["first_half"].get("sharpe_ann"), "sharpe_2nd_half": r["second_half"].get("sharpe_ann"),
                         "hit_rate": r["full"].get("hit_rate"), "worst_trade": r["full"].get("worst_trade"),
                         "max_dd": r["full"].get("max_drawdown")})
        L += _table(rows, ["rule", "time_in_market", "sharpe_full", "sharpe_1st_half", "sharpe_2nd_half", "hit_rate",
                           "worst_trade", "max_dd"]) + [""]
    m = ok("vix_mean_reversion")
    if m:
        L += ["## 4. Does high implied vol mean-revert? (IV-rank factor)", "",
              f"VIX {m['from']} to {m['to']}: change over the next 21 days by VIX's percentile within its trailing year. "
              f"Slope {m['slope_pts_per_pctile']} pts per percentile (t = {m['t_nw']}).", ""]
        L += _table(m["by_percentile"], ["iv_percentile_bucket", "n", "mean_fwd_change_pts", "frac_lower_after", "t_nw"]) + [""]
    L += ["## 5. Single-name studies (collected data)", ""]
    for key in ("ticker_vrp", "iv_rank_reversion", "sentiment_ic", "earnings_moves"):
        r = results.get(key)
        if r is None:
            continue
        if r.get("status") == "insufficient_data":
            L.append(f"* **{key}**: insufficient data ({r['detail']}). Keep `research collect` running.")
        elif key == "ticker_vrp":
            ready = {k: v for k, v in r["tickers"].items() if "status" not in v}
            waiting = [k for k, v in r["tickers"].items() if "status" in v]
            L.append(f"* **ticker_vrp**: {len(ready)} tickers with enough data"
                     + (f"; waiting on {', '.join(waiting)}" if waiting else ""))
            for k, v in ready.items():
                L.append(f"  * {k}: mean VRP {v['mean_vrp_pts']} pts, hit {v['hit_rate']}, t {v['t_nw']} (n={v['n']})")
        else:
            L.append(f"* **{key}**: " + ", ".join(f"{k}={v}" for k, v in r.items() if k not in ("study", "events")))
    L.append("")
    return "\n".join(L)
