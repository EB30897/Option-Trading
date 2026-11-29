"""
Horizon-specific volatility forecasts: HAR-RV, GARCH(1,1), and their ensemble.

Each forecaster is fitted once per ticker per cycle on daily data and then answers
``forecast(h_days)`` = annualised vol of the *average* daily variance over the next
``h_days`` trading days, which is what an option expiring in ``h_days`` is exposed to.

The committee then shrinks the model forecast toward ATM IV
(``final = (1 - s) * model + s * IV``): single-name vol forecasts are noisy and the
market is a strong prior. Shrinkage is configurable and recorded in the audit trail.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Protocol, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.signal import lfilter

from core.schemas import Bar

TRADING_DAYS = 252
Method = Literal["blend", "har", "garch", "ensemble"]


class VolForecaster(Protocol):
    @property
    def name(self) -> str: ...

    def forecast(self, h_days: int) -> float: ...


def daily_variance_proxy(bars: Sequence[Bar], estimator: Literal["close_to_close", "garman_klass"]) -> NDArray[np.float64]:
    """
    Daily variance observations. Garman-Klass uses the intraday range (≈5x more
    efficient than squared returns) plus the overnight gap; it falls back to squared
    close-to-close returns on rows with inconsistent OHLC.
    """
    closes = np.array([b.close for b in bars], dtype=float)
    r = np.diff(np.log(closes))
    if estimator == "close_to_close":
        sq: NDArray[np.float64] = np.asarray(r**2, dtype=np.float64)
        return sq
    o = np.array([b.open for b in bars[1:]], dtype=float)
    h = np.array([b.high for b in bars[1:]], dtype=float)
    lo = np.array([b.low for b in bars[1:]], dtype=float)
    c = closes[1:]
    prev_c = closes[:-1]
    valid = (o > 0) & (lo > 0) & (h >= np.maximum(o, c)) & (lo <= np.minimum(o, c)) & (h > lo)
    with np.errstate(divide="ignore", invalid="ignore"):
        gk = 0.5 * np.log(h / lo) ** 2 - (2 * math.log(2) - 1) * np.log(c / o) ** 2
        overnight = np.log(o / prev_c) ** 2
    out = np.where(valid, np.maximum(gk, 0.0) + overnight, r**2)
    return np.asarray(out, dtype=float)


@dataclass(frozen=True)
class HARForecaster:
    """Corsi (2009) HAR-RV: RV_{t+1} = b0 + b_d RV_t + b_w RV^(5)_t + b_m RV^(22)_t."""

    coef: NDArray[np.float64]
    history: NDArray[np.float64]
    long_run: float
    name: str = "har"

    @classmethod
    def fit(cls, rv: NDArray[np.float64], min_obs: int = 120) -> "HARForecaster":
        if rv.size < max(min_obs, 60):
            raise ValueError(f"HAR needs >= {max(min_obs, 60)} daily observations, got {rv.size}")
        X, y = _har_design(rv)
        coef: NDArray[np.float64] = np.asarray(np.linalg.lstsq(X, y, rcond=None)[0], dtype=np.float64)
        return cls(coef=coef, history=rv.copy(), long_run=float(np.mean(rv)))

    def forecast(self, h_days: int) -> float:
        h_days = max(int(h_days), 1)
        path = list(self.history[-22:])
        floor = 0.05 * self.long_run
        preds = []
        for _ in range(h_days):
            arr = np.array(path)
            x = np.array([1.0, arr[-1], arr[-5:].mean(), arr[-22:].mean()])
            nxt = max(float(x @ self.coef), floor)
            preds.append(nxt)
            path.append(nxt)
        return math.sqrt(float(np.mean(preds)) * TRADING_DAYS)


def _har_design(rv: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    n = rv.size
    rows, ys = [], []
    for t in range(21, n - 1):
        rows.append([1.0, rv[t], rv[t - 4:t + 1].mean(), rv[t - 21:t + 1].mean()])
        ys.append(rv[t + 1])
    X: NDArray[np.float64] = np.array(rows, dtype=float)
    Y: NDArray[np.float64] = np.array(ys, dtype=float)
    return X, Y


@dataclass(frozen=True)
class GARCHForecaster:
    """GARCH(1,1) with variance targeting, Gaussian quasi-MLE."""

    omega: float
    alpha: float
    beta: float
    next_var: float  # sigma^2_{t+1}
    name: str = "garch"

    @property
    def long_run_var(self) -> float:
        return self.omega / max(1.0 - self.alpha - self.beta, 1e-6)

    @classmethod
    def fit(cls, returns: NDArray[np.float64], min_obs: int = 120) -> "GARCHForecaster":
        r = np.asarray(returns, dtype=float)
        if r.size < min_obs:
            raise ValueError(f"GARCH needs >= {min_obs} returns, got {r.size}")
        r = r - r.mean()
        r2 = r**2
        v_l = float(r2.mean())

        def variances(alpha: float, beta: float) -> NDArray[np.float64]:
            omega = v_l * (1.0 - alpha - beta)
            # s2_t = omega + alpha r2_{t-1} + beta s2_{t-1}, seeded at the sample variance
            drive = omega + alpha * np.concatenate([[v_l], r2[:-1]])
            s2, _ = lfilter([1.0], [1.0, -beta], drive, zi=[beta * v_l])
            out: NDArray[np.float64] = np.maximum(np.asarray(s2, dtype=float), 1e-12)
            return out

        def nll(p: NDArray[np.float64]) -> float:
            a, b = float(p[0]), float(p[1])
            if a + b >= 0.999:
                return 1e10
            s2 = variances(a, b)
            return float(0.5 * np.sum(np.log(s2) + r2 / s2))

        best = None
        for a0, b0 in ((0.05, 0.90), (0.10, 0.85), (0.03, 0.95)):
            res = minimize(nll, x0=[a0, b0], bounds=[(1e-6, 0.4), (0.0, 0.998)], method="L-BFGS-B")
            if best is None or res.fun < best.fun:
                best = res
        assert best is not None
        a, b = float(best.x[0]), float(best.x[1])
        s2 = variances(a, b)
        omega = v_l * (1.0 - a - b)
        next_var = omega + a * r2[-1] + b * s2[-1]
        return cls(omega=omega, alpha=a, beta=b, next_var=float(next_var))

    def forecast(self, h_days: int) -> float:
        h_days = max(int(h_days), 1)
        persistence = self.alpha + self.beta
        v_l = self.long_run_var
        k = np.arange(h_days)
        path = v_l + persistence**k * (self.next_var - v_l)
        return math.sqrt(float(np.mean(path)) * TRADING_DAYS)


@dataclass(frozen=True)
class EnsembleForecaster:
    members: tuple[VolForecaster, ...]
    name: str = "ensemble"

    def forecast(self, h_days: int) -> float:
        # Average variances, not vols (Jensen: averaging vols biases low).
        return math.sqrt(float(np.mean([m.forecast(h_days) ** 2 for m in self.members])))


@dataclass(frozen=True)
class ConstantForecaster:
    vol: float
    name: str = "blend"

    def forecast(self, h_days: int) -> float:
        return self.vol


@dataclass(frozen=True)
class ShrunkForecast:
    """Final forecast used by the committee: model shrunk toward market ATM IV."""

    model: VolForecaster
    atm_iv: float
    shrink_to_iv: float
    method_used: str
    note: str = ""

    def forecast(self, h_days: int) -> float:
        m = self.model.forecast(h_days)
        return (1.0 - self.shrink_to_iv) * m + self.shrink_to_iv * self.atm_iv


def build_forecaster(
    bars: Sequence[Bar],
    atm_iv: float,
    hv: float,
    method: Method,
    shrink_to_iv: float,
    hv_weight: float,
    min_obs: int,
    estimator: Literal["close_to_close", "garman_klass"] = "garman_klass",
) -> ShrunkForecast:
    """Fit the configured model; fall back to the HV/IV blend if data are insufficient."""
    if method == "blend":
        return ShrunkForecast(ConstantForecaster(hv_weight * hv + (1 - hv_weight) * atm_iv), atm_iv, 0.0, "blend")
    try:
        closes = np.array([b.close for b in bars], dtype=float)
        rets = np.diff(np.log(closes))
        members: list[VolForecaster] = []
        if method in ("har", "ensemble"):
            members.append(HARForecaster.fit(daily_variance_proxy(bars, estimator), min_obs))
        if method in ("garch", "ensemble"):
            members.append(GARCHForecaster.fit(rets, min_obs))
        model: VolForecaster = members[0] if len(members) == 1 else EnsembleForecaster(tuple(members))
        return ShrunkForecast(model, atm_iv, shrink_to_iv, model.name)
    except (ValueError, np.linalg.LinAlgError) as exc:
        fallback = ConstantForecaster(hv_weight * hv + (1 - hv_weight) * atm_iv)
        return ShrunkForecast(fallback, atm_iv, 0.0, "blend", note=f"{method} unavailable ({exc}); used HV/IV blend")
