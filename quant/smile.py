"""
Volatility-smile fit and the terminal distribution it implies.

The market's risk-neutral distribution of S_T is encoded in the smile (Breeden-
Litzenberger): P(S_T > K) = -dC/dK (undiscounted). Using a flat vol for PoP ignores
the skew, so a short put spread's probability of loss, for example, comes out too low.

Model: implied *variance* quadratic in log-forward-moneyness x = ln(K/F),
    sigma^2(x) = a + b*x + c*x^2,   c >= 0,
fitted by weighted least squares on out-of-the-money quotes (puts below the forward,
calls above), with flat-vol extrapolation beyond the quoted range. The terminal
distribution is built on a dense strike grid from Black-76 prices at the smile vol;
its CDF is forced monotone, so mild butterfly-arbitrage in the fit can't produce
negative probabilities.

A *forecast* distribution keeps the market's smile shape but rescales its level so
ATM vol equals the forecast: ``SmileTerminal(..., vol_scale=forecast_atm / market_atm)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr

from core.schemas import OptionKind
from quant.strategies import PricedContract


@dataclass(frozen=True)
class SmileFit:
    forward: float
    T: float
    a: float
    b: float
    c: float
    x_min: float
    x_max: float
    n_points: int
    rmse_vol: float

    @property
    def atm_vol(self) -> float:
        return math.sqrt(max(self.a, 1e-8))

    def iv(self, K: float | NDArray[np.float64]) -> NDArray[np.float64]:
        x: NDArray[np.float64] = np.clip(np.log(np.asarray(K, dtype=float) / self.forward), self.x_min, self.x_max)
        var = self.a + self.b * x + self.c * x * x
        out: NDArray[np.float64] = np.sqrt(np.maximum(var, 1e-6))
        return out


def fit_smile(
    priced: Sequence[PricedContract], spot: float, T: float, r: float, q: float, min_points: int = 5,
    width_sd: float = 2.5,
) -> SmileFit | None:
    """
    Weighted LS fit on OTM quotes within ``width_sd`` ATM standard deviations of the
    forward (the region that drives PoP/EV; far wings are noisy and are flat-extrapolated).
    Returns ``None`` if the chain is too sparse.
    """
    F = spot * math.exp((r - q) * T)
    otm = [pc for pc in priced
           if (pc.contract.kind is OptionKind.PUT and pc.strike < F)
           or (pc.contract.kind is OptionKind.CALL and pc.strike >= F)]
    if len(otm) < min_points:
        return None
    near = min(otm, key=lambda pc: abs(pc.strike - F))
    half_width = width_sd * near.iv * math.sqrt(max(T, 1e-6))
    rows: list[tuple[float, float, float]] = []
    for pc in otm:
        xi = math.log(pc.strike / F)
        if abs(xi) <= half_width:
            rows.append((xi, pc.iv**2, 1.0 / (pc.contract.spread_pct + 0.005)))
    if len(rows) < min_points:
        return None
    x, y, w = (np.array(col) for col in zip(*rows))
    sw = np.sqrt(w)

    def solve(cols: list[NDArray[np.float64]]) -> NDArray[np.float64]:
        A = np.column_stack(cols) * sw[:, None]
        coef: NDArray[np.float64] = np.linalg.lstsq(A, y * sw, rcond=None)[0]
        return coef

    a, b, c = solve([np.ones_like(x), x, x * x])
    if c < 0:  # concave variance smile is unphysical: refit linear
        a, b = solve([np.ones_like(x), x])
        c = 0.0
    fitted = np.sqrt(np.maximum(a + b * x + c * x * x, 1e-6))
    rmse = float(np.sqrt(np.average((fitted - np.sqrt(y)) ** 2, weights=w)))
    return SmileFit(forward=F, T=T, a=float(a), b=float(b), c=float(c), x_min=float(x.min()),
                    x_max=float(x.max()), n_points=len(rows), rmse_vol=rmse)


def _black_call(F: float, K: NDArray[np.float64], sigma: NDArray[np.float64], T: float) -> NDArray[np.float64]:
    sd = sigma * math.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sd**2) / sd
    return np.asarray(F * ndtr(d1) - K * ndtr(d1 - sd), dtype=float)


@dataclass(frozen=True)
class SmileTerminal:
    """S_T distribution implied by a smile (optionally rescaled, and with drift ``mu``)."""

    smile: SmileFit
    S: float
    T: float
    mu: float
    q: float = 0.0
    vol_scale: float = 1.0
    n_grid: int = 3001
    _k: NDArray[np.float64] = field(init=False, repr=False)
    _cdf: NDArray[np.float64] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        T = max(self.T, 1e-8)
        F = self.forward
        wings = np.array([self.smile.forward * math.exp(self.smile.x_min),
                          self.smile.forward * math.exp(self.smile.x_max)])
        sd_max = float(np.max(self.smile.iv(wings)))
        width = 8.0 * max(sd_max * self.vol_scale, 0.05) * math.sqrt(T)
        k = F * np.exp(np.linspace(-width, width, self.n_grid))
        calls = _black_call(F, k, self._sigma(k), T)
        cdf = 1.0 + np.gradient(calls, k)
        cdf = np.maximum.accumulate(np.clip(cdf, 0.0, 1.0))
        # Pin the tails, then add a vanishing ramp so the inverse CDF is well defined.
        cdf[0], cdf[-1] = 0.0, 1.0
        cdf = cdf + np.linspace(0.0, 1e-12, cdf.size)
        object.__setattr__(self, "_k", k)
        object.__setattr__(self, "_cdf", cdf)

    @property
    def forward(self) -> float:
        return self.S * math.exp((self.mu - self.q) * max(self.T, 1e-8))

    def _sigma(self, K: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.smile.iv(K) * self.vol_scale

    def sigma_at(self, K: float) -> float:
        return float(self._sigma(np.array([K]))[0])

    def cdf(self, x: float) -> float:
        if x <= 0:
            return 0.0
        if math.isinf(x):
            return 1.0
        return float(np.clip(np.interp(x, self._k, self._cdf), 0.0, 1.0))

    def expected_call(self, K: float) -> float:
        k = np.array([K], dtype=float)
        return float(_black_call(self.forward, k, self._sigma(k), max(self.T, 1e-8))[0])

    def quantiles(self, n: int) -> NDArray[np.float64]:
        u = (np.arange(n) + 0.5) / n
        return np.asarray(np.interp(u, self._cdf, self._k), dtype=float)
