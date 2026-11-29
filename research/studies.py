"""
Edge studies. Each returns a plain dict (JSON-serialisable) that ``report.py`` renders.

Index-level studies run on free FRED data today:
  * vrp                  - is implied vol (VIX) a biased forecast of realised S&P 500 vol?
  * conditional_vrp      - does the premium depend on VIX level, term structure, or IV-RV gap?
  * short_vol_timing     - stylised short 1-month variance P&L: always-on vs pre-registered filters
  * vix_mean_reversion   - does high VIX (relative to its own year) mean-revert? (IV-rank factor)

Single-name studies run on what ``research collect`` accumulates (they report
``insufficient_data`` until enough days exist):
  * ticker_vrp           - 30-day constant-maturity IV vs forward realised vol, per ticker
  * iv_rank_reversion    - forward change in ATM IV by IV-rank bucket
  * sentiment_ic         - headline sentiment vs next-day / 5-day returns
  * earnings_moves       - option-implied move vs realised move around earnings

Conventions: vols are annualised decimals; horizons are trading days; "vol points" =
vol x 100. Overlapping-window means use Newey-West SEs with lag = horizon.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from research.db import ResearchDB
from research.stats import (
    forward_realized_vol,
    holm,
    information_coefficient,
    mean_test,
    ols_nw,
    split_halves,
    trailing_realized_vol,
)

H = 21  # VIX is a 30-calendar-day (~21 trading-day) implied vol


def _r(x: float, nd: int = 4) -> float | None:
    return None if x is None or not math.isfinite(x) else round(float(x), nd)


def index_frame(db: ResearchDB, horizon: int = H) -> pd.DataFrame:
    """Daily S&P 500 frame: VIX, VIX3M, close, forward and trailing realised vol."""
    spx = db.series("SP500")
    if spx.empty:
        raise LookupError("no SP500 series: run `python -m research collect --public` first")
    df = pd.concat({"vix": db.series("VIXCLS") / 100, "vix3m": db.series("VXVCLS") / 100, "spx": spx}, axis=1)
    df = df.dropna(subset=["spx"]).ffill(limit=2)
    df["rv_fwd"] = forward_realized_vol(df["spx"], horizon)
    df["rv_trail"] = trailing_realized_vol(df["spx"], horizon)
    df["vrp"] = df["vix"] - df["rv_fwd"]  # vol points / 100
    df["vrp_var"] = df["vix"] ** 2 - df["rv_fwd"] ** 2
    df["ts_ratio"] = df["vix"] / df["vix3m"]
    df["gap"] = df["vix"] - df["rv_trail"]
    return df


def _bucket_stats(d: pd.DataFrame, by: pd.Series, horizon: int) -> list[dict[str, Any]]:
    rows = []
    for label, g in d.groupby(by, observed=True):
        mt = mean_test(g["vrp"], horizon)
        rows.append({"bucket": str(label), "n": int(len(g)), "mean_vrp_pts": _r(mt.mean * 100, 2),
                     "median_vrp_pts": _r(g["vrp"].median() * 100, 2), "hit_rate": _r((g["vrp"] > 0).mean(), 3),
                     "p5_vrp_pts": _r(g["vrp"].quantile(0.05) * 100, 2), "t_nw": _r(mt.t_nw, 2)})
    return rows


# ---- index studies -----------------------------------------------------------------------


def vrp(db: ResearchDB, horizon: int = H) -> dict[str, Any]:
    d = index_frame(db, horizon).dropna(subset=["vix", "rv_fwd"])
    mt = mean_test(d["vrp"], horizon)
    worst = d["vrp"].nsmallest(60)
    episodes: dict[str, float] = {}
    for day, v in worst.items():  # one entry per month: the worst day in that episode
        key = f"{day:%Y-%m}"
        episodes.setdefault(key, round(float(v) * 100, 1))
    halves = []
    for part in split_halves(d["vrp"]):
        m = mean_test(part, horizon)
        halves.append({"from": f"{part.index[0]:%Y-%m-%d}", "to": f"{part.index[-1]:%Y-%m-%d}",
                       "mean_vrp_pts": _r(m.mean * 100, 2), "hit_rate": _r((part > 0).mean(), 3), "t_nw": _r(m.t_nw, 2)})
    return {
        "study": "vrp", "horizon_days": horizon, "n": mt.n,
        "from": f"{d.index[0]:%Y-%m-%d}", "to": f"{d.index[-1]:%Y-%m-%d}",
        "mean_vix_pts": _r(d["vix"].mean() * 100, 2), "mean_rv_fwd_pts": _r(d["rv_fwd"].mean() * 100, 2),
        "mean_vrp_pts": _r(mt.mean * 100, 2), "median_vrp_pts": _r(d["vrp"].median() * 100, 2),
        "hit_rate": _r((d["vrp"] > 0).mean(), 3), "t_nw": _r(mt.t_nw, 2), "p": mt.p_value,
        "p1_vrp_pts": _r(d["vrp"].quantile(0.01) * 100, 1), "p5_vrp_pts": _r(d["vrp"].quantile(0.05) * 100, 1),
        "worst_episodes_pts": dict(list(episodes.items())[:5]), "halves": halves,
    }


def conditional_vrp(db: ResearchDB, horizon: int = H) -> dict[str, Any]:
    d = index_frame(db, horizon).dropna(subset=["vix", "vix3m", "rv_fwd", "rv_trail"])
    ts_bins = pd.cut(d["ts_ratio"], [0, 0.85, 0.95, 1.0, 10], labels=["<0.85", "0.85-0.95", "0.95-1.00", ">1.00 (backwardation)"])
    tests = {
        # Each is a pre-specified contrast; p-values are Holm-adjusted across the family.
        "backwardation_vs_contango": (d["ts_ratio"] > 1.0, d["ts_ratio"] <= 1.0),
        "vix_top_vs_bottom_quintile": (d["vix"] >= d["vix"].quantile(0.8), d["vix"] <= d["vix"].quantile(0.2)),
        "gap_top_vs_bottom_quintile": (d["gap"] >= d["gap"].quantile(0.8), d["gap"] <= d["gap"].quantile(0.2)),
        "gap_negative_vs_positive": (d["gap"] < 0, d["gap"] >= 0),
    }
    contrasts, pvals = {}, {}
    for name, (a, b) in tests.items():
        sub = d[a | b]
        res = ols_nw(sub["vrp"], a[a | b].astype(float), horizon)  # slope = mean(a) - mean(b)
        hit = (sub.loc[a[a | b], "vrp"] > 0).mean() - (sub.loc[b[a | b], "vrp"] > 0).mean()
        contrasts[name] = {"n_a": int(a.sum()), "n_b": int(b.sum()), "diff_mean_vrp_pts": _r(res["slope"] * 100, 2),
                           "diff_hit_rate": _r(hit, 3), "t_nw": _r(res["t_nw"], 2), "p": res["p"]}
        pvals[name] = res["p"]
    for name, p in holm(pvals).items():
        contrasts[name]["p_holm"] = _r(p, 4)
    return {
        "study": "conditional_vrp", "n": int(len(d)),
        "by_term_structure": _bucket_stats(d, ts_bins, horizon),
        "by_vix_quintile": _bucket_stats(d, pd.qcut(d["vix"], 5), horizon),
        "by_gap_quintile": _bucket_stats(d, pd.qcut(d["gap"], 5), horizon),
        "contrasts": contrasts,
    }


def _strategy_stats(pnl: pd.Series, horizon: int) -> dict[str, Any]:
    """Stats from non-overlapping monthly entries, averaged over all 21 start offsets."""
    if pnl.dropna().empty:
        return {"n_trades": 0}
    sharpes, means, hits, worst, mdds = [], [], [], [], []
    for off in range(horizon):
        s = pnl.iloc[off::horizon].dropna()
        if len(s) < 6:
            continue
        sd = s.std(ddof=1)
        sharpes.append(s.mean() / sd * math.sqrt(252 / horizon) if sd > 0 else math.nan)
        means.append(s.mean())
        active = s[s != 0]  # months the filter stood aside earn 0: not a win and not a loss
        hits.append((active > 0).mean() if len(active) else math.nan)
        worst.append(s.min())
        cum = s.cumsum()
        mdds.append(float((cum - cum.cummax()).min()))
    return {"n_trades_per_offset": int(len(pnl.iloc[::horizon].dropna())), "mean_pnl": _r(float(np.nanmean(means)), 4),
            "sharpe_ann": _r(float(np.nanmean(sharpes)), 2), "hit_rate": _r(float(np.nanmean(hits)), 3),
            "worst_trade": _r(float(np.nanmin(worst)), 3), "max_drawdown": _r(float(np.nanmean(mdds)), 3)}


def short_vol_timing(db: ResearchDB, horizon: int = H) -> dict[str, Any]:
    """
    Stylised short one-month variance swap entered at the VIX level, held to maturity:
    P&L per unit vega notional = (K^2 - RV^2) / (2K), with K = VIX. This is not an
    options strategy; it isolates the timing question the bot faces when selling premium.
    Thresholds are conventional round numbers (ratio 1.0, gap 0), not optimised. They were
    chosen after an exploratory look at the bucket tables, so this is not a strict
    pre-registration: confirm on data the rules have not seen.
    """
    d = index_frame(db, horizon).dropna(subset=["vix", "vix3m", "rv_fwd", "rv_trail"])
    pnl = (d["vix"] ** 2 - d["rv_fwd"] ** 2) / (2 * d["vix"])
    rules = {
        "always": pd.Series(True, index=d.index),
        "contango_only (VIX/VIX3M <= 1)": d["ts_ratio"] <= 1.0,
        "rich_only (VIX > trailing RV)": d["gap"] > 0,
        "contango_and_rich": (d["ts_ratio"] <= 1.0) & (d["gap"] > 0),
    }
    out: dict[str, Any] = {"study": "short_vol_timing", "pnl_units": "vol points per unit vega notional / 100",
                           "rules": {}}
    first, second = split_halves(pnl)
    for name, mask in rules.items():
        gated = pnl.where(mask, 0.0)  # flat (0 P&L) when the filter says stand aside
        out["rules"][name] = {
            "time_in_market": _r(float(mask.mean()), 3),
            "full": _strategy_stats(gated, horizon),
            "first_half": _strategy_stats(gated.loc[first.index], horizon),
            "second_half": _strategy_stats(gated.loc[second.index], horizon),
        }
    out["halves"] = [f"{first.index[0]:%Y-%m} to {first.index[-1]:%Y-%m}", f"{second.index[0]:%Y-%m} to {second.index[-1]:%Y-%m}"]
    return out


def vix_mean_reversion(db: ResearchDB, horizon: int = H) -> dict[str, Any]:
    vix = db.series("VIXCLS") / 100
    if len(vix) < 252 + horizon:
        raise LookupError("not enough VIXCLS history: run `python -m research collect --public` first")
    df = pd.DataFrame({"vix": vix})
    df["pct_1y"] = df["vix"].rolling(252).apply(lambda w: (w[:-1] < w[-1]).mean() * 100, raw=True)
    df["fwd_change_pts"] = (df["vix"].shift(-horizon) - df["vix"]) * 100
    d = df.dropna()
    rows = []
    for label, g in d.groupby(pd.cut(d["pct_1y"], [-1, 20, 40, 60, 80, 101], labels=["0-20", "20-40", "40-60", "60-80", "80-100"]), observed=True):
        mt = mean_test(g["fwd_change_pts"], horizon)
        rows.append({"iv_percentile_bucket": str(label), "n": int(len(g)), "mean_fwd_change_pts": _r(mt.mean, 2),
                     "frac_lower_after": _r((g["fwd_change_pts"] < 0).mean(), 3), "t_nw": _r(mt.t_nw, 2)})
    reg = ols_nw(d["fwd_change_pts"], d["pct_1y"], horizon)
    return {"study": "vix_mean_reversion", "from": f"{d.index[0]:%Y-%m-%d}", "to": f"{d.index[-1]:%Y-%m-%d}",
            "by_percentile": rows, "slope_pts_per_pctile": _r(reg["slope"], 4), "t_nw": _r(reg["t_nw"], 2)}


# ---- single-name studies on collected data -------------------------------------------------


def _need(n_have: int, n_need: int, what: str) -> dict[str, Any] | None:
    if n_have < n_need:
        return {"status": "insufficient_data", "detail": f"{what}: have {n_have}, need {n_need}"}
    return None


def ticker_vrp(db: ResearchDB, horizon: int = H, min_days: int = 60) -> dict[str, Any]:
    cm = db.frame("SELECT ticker, day, atm_iv FROM surface WHERE expiration = '' AND dte = 30 ORDER BY day")
    out: dict[str, Any] = {"study": "ticker_vrp", "tickers": {}}
    for t, g in cm.groupby("ticker"):
        iv = pd.Series(g["atm_iv"].to_numpy(), index=pd.to_datetime(g["day"]))
        rv = forward_realized_vol(db.closes(str(t)), horizon).reindex(iv.index)
        d = pd.DataFrame({"iv": iv, "rv": rv}).dropna()
        short = _need(len(d), min_days, f"{t} days with IV and forward RV")
        if short:
            out["tickers"][t] = short
            continue
        mt = mean_test(d["iv"] - d["rv"], horizon)
        out["tickers"][t] = {"n": mt.n, "mean_vrp_pts": _r(mt.mean * 100, 2), "hit_rate": _r(((d["iv"] - d["rv"]) > 0).mean(), 3),
                             "t_nw": _r(mt.t_nw, 2)}
    return out


def iv_rank_reversion(db: ResearchDB, horizon: int = H, lookback: int = 252, min_days: int = 120) -> dict[str, Any]:
    cm = db.frame("SELECT ticker, day, atm_iv FROM surface WHERE expiration = '' AND dte = 30 ORDER BY day")
    pooled = []
    for t, g in cm.groupby("ticker"):
        iv = pd.Series(g["atm_iv"].to_numpy(), index=pd.to_datetime(g["day"]))
        lb = min(lookback, max(len(iv) // 2, 20))
        lo, hi = iv.rolling(lb).min(), iv.rolling(lb).max()
        rank = (iv - lo) / (hi - lo) * 100
        pooled.append(pd.DataFrame({"rank": rank, "fwd": (iv.shift(-horizon) - iv) * 100}).dropna())
    d = pd.concat(pooled) if pooled else pd.DataFrame(columns=["rank", "fwd"])
    short = _need(len(d), min_days, "ticker-days with IV rank and forward IV")
    if short:
        return {"study": "iv_rank_reversion", **short}
    reg = ols_nw(d["fwd"].to_numpy(), d["rank"].to_numpy(), horizon)
    return {"study": "iv_rank_reversion", "n": int(len(d)), "slope_pts_per_rank": _r(reg["slope"], 4),
            "t_nw": _r(reg["t_nw"], 2), "ic": _r(information_coefficient(d["rank"], d["fwd"]), 3)}


def sentiment_ic(db: ResearchDB, min_days: int = 60) -> dict[str, Any]:
    h = db.frame("SELECT ticker, day, polarity, impact FROM headlines")
    if h.empty:
        return {"study": "sentiment_ic", "status": "insufficient_data", "detail": "no headlines collected"}
    h["w"] = h["polarity"] * h["impact"]
    daily = h.groupby(["ticker", "day"])["w"].mean().reset_index()
    rows = []
    for t, g in daily.groupby("ticker"):
        c = db.closes(str(t))
        if c.empty:
            continue
        sig = pd.Series(g["w"].to_numpy(), index=pd.to_datetime(g["day"]))
        r1 = np.log(c).diff().shift(-1)
        r5 = (np.log(c).shift(-5) - np.log(c))
        rows.append(pd.DataFrame({"sig": sig, "r1": r1.reindex(sig.index), "r5": r5.reindex(sig.index)}).dropna())
    d = pd.concat(rows) if rows else pd.DataFrame(columns=["sig", "r1", "r5"])
    short = _need(len(d), min_days, "ticker-days with sentiment and forward return")
    if short:
        return {"study": "sentiment_ic", **short}
    return {"study": "sentiment_ic", "n": int(len(d)), "ic_next_day": _r(information_coefficient(d["sig"], d["r1"]), 3),
            "ic_5_day": _r(information_coefficient(d["sig"], d["r5"]), 3),
            "slope_5d": ols_nw(d["r5"].to_numpy(), d["sig"].to_numpy(), 5)}


def earnings_moves(db: ResearchDB, min_events: int = 8) -> dict[str, Any]:
    ev = db.frame("SELECT ticker, day FROM events WHERE kind = 'earnings'")
    rows = []
    for _, e in ev.iterrows():
        t, day = str(e["ticker"]), pd.Timestamp(e["day"])
        c = db.closes(t)
        before, after = c[c.index < day], c[c.index > day]
        if before.empty or after.empty:
            continue
        b_day = before.index[-1]
        surf = db.frame("SELECT dte, atm_iv FROM surface WHERE ticker=? AND day=? AND expiration > ? AND expiration != '' "
                        "ORDER BY expiration LIMIT 1", (t, f"{b_day:%Y-%m-%d}", f"{day:%Y-%m-%d}"))
        if surf.empty:
            continue
        T = max(int(surf["dte"].iloc[0]), 1) / 365
        implied = float(surf["atm_iv"].iloc[0]) * math.sqrt(T) * math.sqrt(2 / math.pi)  # E|move| under the IV
        realized = abs(float(after.iloc[0]) / float(before.iloc[-1]) - 1)
        rows.append({"ticker": t, "day": f"{day:%Y-%m-%d}", "implied_abs_move": implied, "realized_abs_move": realized})
    short = _need(len(rows), min_events, "earnings events with a pre-event surface snapshot")
    if short:
        return {"study": "earnings_moves", **short}
    d = pd.DataFrame(rows)
    ratio = d["realized_abs_move"] / d["implied_abs_move"]
    return {"study": "earnings_moves", "n": int(len(d)), "median_realized_over_implied": _r(float(ratio.median()), 3),
            "frac_realized_exceeds_implied": _r(float((ratio > 1).mean()), 3), "events": rows[-20:]}


INDEX_STUDIES = (vrp, conditional_vrp, short_vol_timing, vix_mean_reversion)
COLLECTED_STUDIES = (ticker_vrp, iv_rank_reversion, sentiment_ic, earnings_moves)
