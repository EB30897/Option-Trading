"""
Statistics for edge research, chosen for the traps in financial data:

* Overlapping horizons (21-day forward returns sampled daily) make consecutive
  observations share 20/21 of their information. Naive t-stats are inflated by
  roughly sqrt(horizon). Use Newey-West HAC standard errors with lag >= horizon.
* Fat tails: report medians, hit rates and tail quantiles, not just means.
* Data mining: testing many conditions inflates false positives. Adjust with Holm.
* Regime instability: check that an effect holds in both halves of the sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr


@dataclass(frozen=True)
class MeanTest:
    n: int
    mean: float
    se_nw: float
    t_nw: float
    p_value: float

    def as_dict(self) -> dict[str, float]:
        return {"n": self.n, "mean": self.mean, "se_nw": self.se_nw, "t_nw": self.t_nw, "p": self.p_value}


def newey_west_se(x: np.ndarray, lag: int) -> float:
    """HAC standard error of the sample mean (Bartlett kernel)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 3:
        return math.nan
    e = x - x.mean()
    gamma0 = float(e @ e) / n
    s = gamma0
    for k in range(1, min(lag, n - 1) + 1):
        w = 1.0 - k / (lag + 1.0)
        s += 2.0 * w * float(e[k:] @ e[:-k]) / n
    return math.sqrt(max(s, 0.0) / n)


def mean_test(x: np.ndarray | pd.Series, lag: int) -> MeanTest:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    se = newey_west_se(arr, lag)
    m = float(arr.mean()) if arr.size else math.nan
    t = m / se if se and se > 0 else math.nan
    p = float(2 * (1 - norm.cdf(abs(t)))) if math.isfinite(t) else math.nan
    return MeanTest(n=int(arr.size), mean=m, se_nw=se, t_nw=t, p_value=p)


def ols_nw(y: np.ndarray | pd.Series, x: np.ndarray | pd.Series, lag: int) -> dict[str, float]:
    """y = a + b x with Newey-West t-stat on the slope."""
    y_, x_ = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    ok = np.isfinite(y_) & np.isfinite(x_)
    y_, x_ = y_[ok], x_[ok]
    n = y_.size
    if n < 10 or float(np.std(x_)) == 0.0:  # too few points, or a constant regressor (e.g. an empty group)
        return {"n": n, "intercept": math.nan, "slope": math.nan, "t_nw": math.nan, "p": math.nan, "r2": math.nan}
    X = np.column_stack([np.ones(n), x_])
    beta, *_ = np.linalg.lstsq(X, y_, rcond=None)
    resid = y_ - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)
    u = X * resid[:, None]
    S = u.T @ u
    for k in range(1, min(lag, n - 1) + 1):
        w = 1.0 - k / (lag + 1.0)
        G = u[k:].T @ u[:-k]
        S += w * (G + G.T)
    cov = xtx_inv @ S @ xtx_inv
    se = math.sqrt(max(cov[1, 1], 0.0))
    t = float(beta[1] / se) if se > 0 else math.nan
    r2 = 1.0 - float(resid @ resid) / float(((y_ - y_.mean()) ** 2).sum())
    return {"n": n, "intercept": float(beta[0]), "slope": float(beta[1]), "t_nw": t,
            "p": float(2 * (1 - norm.cdf(abs(t)))) if math.isfinite(t) else math.nan, "r2": r2}


def information_coefficient(signal: pd.Series, fwd: pd.Series) -> float:
    """Spearman rank correlation between a signal and the forward outcome."""
    df = pd.concat([signal, fwd], axis=1).dropna()
    if len(df) < 10:
        return math.nan
    rho = spearmanr(df.iloc[:, 0], df.iloc[:, 1]).statistic
    return float(rho)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (controls family-wise error)."""
    items = sorted(((p if math.isfinite(p) else 1.0, k) for k, p in pvalues.items()))
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def forward_realized_vol(closes: pd.Series, horizon: int, periods_per_year: int = 252) -> pd.Series:
    """Annualised realised vol over the NEXT ``horizon`` returns (zero-mean, close-to-close)."""
    r2 = np.log(closes).diff() ** 2
    fwd = r2[::-1].rolling(horizon).sum()[::-1].shift(-1)  # sum of r^2 over t+1..t+horizon
    return np.sqrt(fwd * periods_per_year / horizon)


def trailing_realized_vol(closes: pd.Series, horizon: int, periods_per_year: int = 252) -> pd.Series:
    r2 = np.log(closes).diff() ** 2
    return np.sqrt(r2.rolling(horizon).sum() * periods_per_year / horizon)


def split_halves(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    mid = len(s) // 2
    return s.iloc[:mid], s.iloc[mid:]
