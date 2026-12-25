"""
Deterministic options mathematics.

Everything numeric in the trading committee comes from this module: no agent (and no
LLM) is ever allowed to "estimate" a price, Greek, probability or expected value.

Conventions
-----------
* ``S`` spot, ``K`` strike, ``T`` time to expiry in years (ACT/365), ``r`` continuously
  compounded risk-free rate, ``q`` continuous dividend yield, ``sigma`` annualised vol.
* Prices are **per share**. Multiply by the contract multiplier (100) for dollars.
* Greeks are reported in trader units:
    - ``delta``  dV/dS
    - ``gamma``  d2V/dS2
    - ``theta``  dV per **calendar day** (negative for long premium)
    - ``vega``   dV per **1 vol point** (sigma +0.01)
    - ``rho``    dV per **1% rate move** (r +0.01)
* Strategy P&L functions work on a list of :class:`Leg` and treat a position as a
  piecewise-linear payoff at expiry, which lets breakevens, max loss/gain and
  probability of profit be computed *exactly* rather than by sampling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, Protocol, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

OptionKind = Literal["call", "put"]

TRADING_DAYS = 252
CALENDAR_DAYS = 365.0
CONTRACT_MULTIPLIER = 100

_MIN_T = 1e-8
_MIN_SIGMA = 1e-8
_SQRT_2PI = math.sqrt(2.0 * math.pi)


# --------------------------------------------------------------------------------------
# Black-Scholes-Merton (European, continuous dividend yield)
# --------------------------------------------------------------------------------------


def _d1_d2(
    S: ArrayLike, K: ArrayLike, T: ArrayLike, r: float, sigma: ArrayLike, q: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    S_ = np.asarray(S, dtype=float)
    K_ = np.asarray(K, dtype=float)
    T_ = np.maximum(np.asarray(T, dtype=float), _MIN_T)
    sig = np.maximum(np.asarray(sigma, dtype=float), _MIN_SIGMA)
    vol_sqrt_t = sig * np.sqrt(T_)
    d1 = (np.log(S_ / K_) + (r - q + 0.5 * sig**2) * T_) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def bsm_price(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: float,
    sigma: ArrayLike,
    kind: OptionKind,
    q: float = 0.0,
) -> NDArray[np.float64] | float:
    """Black-Scholes-Merton price. Vectorised over S, K, T, sigma."""
    S_ = np.asarray(S, dtype=float)
    K_ = np.asarray(K, dtype=float)
    T_ = np.asarray(T, dtype=float)
    d1, d2 = _d1_d2(S_, K_, T_, r, sigma, q)
    df_r = np.exp(-r * np.maximum(T_, 0.0))
    df_q = np.exp(-q * np.maximum(T_, 0.0))
    if kind == "call":
        price = S_ * df_q * ndtr(d1) - K_ * df_r * ndtr(d2)
        intrinsic = np.maximum(S_ - K_, 0.0)
    elif kind == "put":
        price = K_ * df_r * ndtr(-d2) - S_ * df_q * ndtr(-d1)
        intrinsic = np.maximum(K_ - S_, 0.0)
    else:  # pragma: no cover - guarded by Literal
        raise ValueError(f"unknown option kind {kind!r}")
    out = np.where(T_ <= _MIN_T, intrinsic, price)
    return float(out) if out.ndim == 0 else out


@dataclass(frozen=True, slots=True)
class Greeks:
    delta: float
    gamma: float
    theta: float  # per calendar day
    vega: float  # per 1 vol point
    rho: float  # per 1% rate move

    def scaled(self, factor: float) -> "Greeks":
        return Greeks(
            self.delta * factor,
            self.gamma * factor,
            self.theta * factor,
            self.vega * factor,
            self.rho * factor,
        )

    def __add__(self, other: "Greeks") -> "Greeks":
        return Greeks(
            self.delta + other.delta,
            self.gamma + other.gamma,
            self.theta + other.theta,
            self.vega + other.vega,
            self.rho + other.rho,
        )

    @staticmethod
    def zero() -> "Greeks":
        return Greeks(0.0, 0.0, 0.0, 0.0, 0.0)


def bsm_greeks(
    S: float, K: float, T: float, r: float, sigma: float, kind: OptionKind, q: float = 0.0
) -> Greeks:
    """Closed-form BSM Greeks for a single European option (per share, trader units)."""
    T = max(T, _MIN_T)
    sigma = max(sigma, _MIN_SIGMA)
    d1, d2 = (float(x) for x in _d1_d2(S, K, T, r, sigma, q))
    sqrt_t = math.sqrt(T)
    df_r = math.exp(-r * T)
    df_q = math.exp(-q * T)
    pdf_d1 = math.exp(-0.5 * d1 * d1) / _SQRT_2PI

    gamma = df_q * pdf_d1 / (S * sigma * sqrt_t)
    vega = S * df_q * pdf_d1 * sqrt_t
    common_theta = -(S * df_q * pdf_d1 * sigma) / (2.0 * sqrt_t)

    if kind == "call":
        delta = df_q * float(ndtr(d1))
        theta = common_theta - r * K * df_r * float(ndtr(d2)) + q * S * df_q * float(ndtr(d1))
        rho = K * T * df_r * float(ndtr(d2))
    else:
        delta = -df_q * float(ndtr(-d1))
        theta = common_theta + r * K * df_r * float(ndtr(-d2)) - q * S * df_q * float(ndtr(-d1))
        rho = -K * T * df_r * float(ndtr(-d2))

    return Greeks(
        delta=delta,
        gamma=gamma,
        theta=theta / CALENDAR_DAYS,
        vega=vega / 100.0,
        rho=rho / 100.0,
    )


def implied_volatility(
    price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    kind: OptionKind,
    q: float = 0.0,
    lo: float = 1e-4,
    hi: float = 5.0,
    tol: float = 1e-8,
) -> float | None:
    """
    Invert BSM for sigma using Brent's method (bracketed, guaranteed convergence).

    Returns ``None`` when the price violates no-arbitrage bounds (e.g. below
    discounted intrinsic, a common artefact of stale quotes) instead of returning
    a misleading number.
    """
    if price <= 0 or T <= 0 or S <= 0 or K <= 0:
        return None
    df_r = math.exp(-r * T)
    df_q = math.exp(-q * T)
    if kind == "call":
        lower, upper = max(S * df_q - K * df_r, 0.0), S * df_q
    else:
        lower, upper = max(K * df_r - S * df_q, 0.0), K * df_r
    if not (lower - 1e-10 <= price < upper):
        return None

    def f(sig: float) -> float:
        return float(bsm_price(S, K, T, r, sig, kind, q)) - price

    f_lo, f_hi = f(lo), f(hi)
    if f_lo > 0:  # price below the lowest-vol price: essentially intrinsic
        return lo
    if f_hi < 0:
        return None
    return float(brentq(f, lo, hi, xtol=tol, maxiter=200))


# --------------------------------------------------------------------------------------
# American options: Crank-Nicolson finite differences (+ CRR binomial cross-check)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FDMResult:
    price: float
    delta: float
    gamma: float
    early_exercise_premium: float


def american_price_fdm(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    kind: OptionKind,
    q: float = 0.0,
    n_space: int = 400,
    n_time: int = 400,
    width_sd: float = 5.0,
) -> FDMResult:
    """
    American option via Crank-Nicolson finite differences in log-price.

    * Uniform grid in x = ln(S), spanning +/- ``width_sd`` standard deviations.
    * Rannacher start-up (4 fully-implicit quarter steps) damps the payoff kink.
    * Early exercise is enforced by projection onto the payoff after every step,
      which converges to the linear-complementarity solution as dt -> 0.
    * Delta/Gamma are read off the grid (central differences in S).
    """
    if T <= 0:
        intrinsic = max(S - K, 0.0) if kind == "call" else max(K - S, 0.0)
        return FDMResult(intrinsic, 0.0, 0.0, 0.0)

    sigma = max(sigma, _MIN_SIGMA)
    half_width = width_sd * sigma * math.sqrt(T) + abs(math.log(S / K))
    n_space += n_space % 2  # even -> S sits exactly on the centre node
    x0 = math.log(S)
    x = np.linspace(x0 - half_width, x0 + half_width, n_space + 1)
    dx = x[1] - x[0]
    s_grid = np.exp(x)
    payoff = np.maximum(s_grid - K, 0.0) if kind == "call" else np.maximum(K - s_grid, 0.0)

    nu = r - q - 0.5 * sigma**2
    a = 0.5 * sigma**2 / dx**2
    b = nu / (2.0 * dx)
    # L V_i = lower*V_{i-1} + diag*V_i + upper*V_{i+1}
    lower_c = a - b
    diag_c = -2.0 * a - r
    upper_c = a + b

    def boundaries(tau: float) -> tuple[float, float]:
        if kind == "call":
            hi_val = max(s_grid[-1] - K, s_grid[-1] * math.exp(-q * tau) - K * math.exp(-r * tau))
            return 0.0, hi_val
        lo_val = max(K - s_grid[0], K * math.exp(-r * tau) - s_grid[0] * math.exp(-q * tau))
        return lo_val, 0.0

    def step(v: NDArray[np.float64], dt: float, theta: float, tau_new: float) -> NDArray[np.float64]:
        # (I - theta*dt*L) V_new = (I + (1-theta)*dt*L) V_old on interior nodes
        m = n_space - 1
        interior = v[1:-1]
        rhs = interior + (1 - theta) * dt * (
            lower_c * v[:-2] + diag_c * interior + upper_c * v[2:]
        )
        lo_bc, hi_bc = boundaries(tau_new)
        rhs[0] += theta * dt * lower_c * lo_bc
        rhs[-1] += theta * dt * upper_c * hi_bc
        ab = np.zeros((3, m))
        ab[0, 1:] = -theta * dt * upper_c
        ab[1, :] = 1.0 - theta * dt * diag_c
        ab[2, :-1] = -theta * dt * lower_c
        new_interior = solve_banded((1, 1), ab, rhs)
        out = np.empty_like(v)
        out[0], out[-1] = lo_bc, hi_bc
        out[1:-1] = new_interior
        return np.maximum(out, payoff)  # early-exercise projection

    v = payoff.copy()
    dt = T / n_time
    tau = 0.0
    rannacher_steps = 4
    for _ in range(rannacher_steps):
        tau += dt / 4
        v = step(v, dt / 4, theta=1.0, tau_new=tau)
    for _ in range(n_time - 1):
        tau += dt
        v = step(v, dt, theta=0.5, tau_new=tau)

    i = n_space // 2
    price = float(v[i])
    # Non-uniform central differences in S space
    s_m, s_0, s_p = s_grid[i - 1], s_grid[i], s_grid[i + 1]
    v_m, v_0, v_p = v[i - 1], v[i], v[i + 1]
    h1, h2 = s_0 - s_m, s_p - s_0
    delta = float((v_p * h1**2 - v_m * h2**2 + v_0 * (h2**2 - h1**2)) / (h1 * h2 * (h1 + h2)))
    gamma = float(2.0 * (v_p * h1 + v_m * h2 - v_0 * (h1 + h2)) / (h1 * h2 * (h1 + h2)))
    european = float(bsm_price(S, K, T, r, sigma, kind, q))
    # American >= European is a no-arbitrage bound; enforce it against O(dx^2, dt^2)
    # discretisation error when the early-exercise premium is ~0.
    price = max(price, european)
    return FDMResult(price, delta, gamma, price - european)


def american_price_binomial(
    S: float, K: float, T: float, r: float, sigma: float, kind: OptionKind, q: float = 0.0, steps: int = 1000
) -> float:
    """Cox-Ross-Rubinstein binomial tree (vectorised). Used as an FDM cross-check."""
    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    disc = math.exp(-r * dt)
    j = np.arange(steps + 1)
    s_t = S * u ** (steps - j) * d**j
    v = np.maximum(s_t - K, 0.0) if kind == "call" else np.maximum(K - s_t, 0.0)
    for n in range(steps - 1, -1, -1):
        s_t = S * u ** (n - np.arange(n + 1)) * d ** np.arange(n + 1)
        cont = disc * (p * v[:-1] + (1 - p) * v[1:])
        ex = np.maximum(s_t - K, 0.0) if kind == "call" else np.maximum(K - s_t, 0.0)
        v = np.maximum(cont, ex)
    return float(v[0])


# --------------------------------------------------------------------------------------
# Volatility analytics
# --------------------------------------------------------------------------------------


def log_returns(closes: Sequence[float] | NDArray[np.float64]) -> NDArray[np.float64]:
    c = np.asarray(closes, dtype=float)
    if c.size < 2 or np.any(c <= 0):
        raise ValueError("need >= 2 strictly positive closes")
    out: NDArray[np.float64] = np.diff(np.log(c))
    return out


def historical_volatility(
    closes: Sequence[float] | NDArray[np.float64], window: int = 30, periods_per_year: int = TRADING_DAYS
) -> float:
    """Annualised close-to-close realised volatility over the last ``window`` returns."""
    rets = log_returns(closes)
    if rets.size < window:
        raise ValueError(f"need {window + 1} closes for a {window}-day HV, got {rets.size + 1}")
    return float(np.std(rets[-window:], ddof=1) * math.sqrt(periods_per_year))


def rolling_historical_volatility(
    closes: Sequence[float] | NDArray[np.float64], window: int = 30, periods_per_year: int = TRADING_DAYS
) -> NDArray[np.float64]:
    """Series of annualised rolling HVs (one per day once ``window`` returns exist)."""
    rets = log_returns(closes)
    if rets.size < window:
        return np.array([], dtype=float)
    view = np.lib.stride_tricks.sliding_window_view(rets, window)
    out: NDArray[np.float64] = np.asarray(np.std(view, axis=1, ddof=1) * math.sqrt(periods_per_year), dtype=np.float64)
    return out


def iv_rank(current_iv: float, iv_history: Sequence[float] | NDArray[np.float64]) -> float:
    """IV Rank in [0, 100]: where current IV sits within the trailing min-max range."""
    h = np.asarray(iv_history, dtype=float)
    h = h[np.isfinite(h)]
    if h.size == 0:
        raise ValueError("empty IV history")
    lo, hi = float(h.min()), float(h.max())
    if hi - lo < 1e-12:
        return 50.0
    return float(np.clip((current_iv - lo) / (hi - lo) * 100.0, 0.0, 100.0))


def iv_percentile(current_iv: float, iv_history: Sequence[float] | NDArray[np.float64]) -> float:
    """IV Percentile in [0, 100]: % of trailing observations strictly below current IV."""
    h = np.asarray(iv_history, dtype=float)
    h = h[np.isfinite(h)]
    if h.size == 0:
        raise ValueError("empty IV history")
    return float(np.mean(h < current_iv) * 100.0)


def expected_move(S: float, iv: float, T: float) -> float:
    """One-standard-deviation expected move implied by ``iv`` over ``T`` years."""
    return S * iv * math.sqrt(max(T, 0.0))


# --------------------------------------------------------------------------------------
# Strategy-level risk / reward (piecewise-linear payoff, exact)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Leg:
    """One option leg. ``qty`` > 0 is long, < 0 is short (in contracts-per-unit)."""

    kind: OptionKind
    strike: float
    qty: int
    premium: float  # per-share fill price assumed for this leg (positive number)
    iv: float | None = None


def net_debit(legs: Sequence[Leg]) -> float:
    """Per-share cash paid to open (negative => net credit received)."""
    return float(sum(leg.qty * leg.premium for leg in legs))


def payoff_at_expiry(legs: Sequence[Leg], s_t: ArrayLike) -> NDArray[np.float64]:
    """Per-share intrinsic value of the position at expiry (excludes entry cost)."""
    s = np.asarray(s_t, dtype=float)
    total = np.zeros_like(s)
    for leg in legs:
        intrinsic = np.maximum(s - leg.strike, 0.0) if leg.kind == "call" else np.maximum(leg.strike - s, 0.0)
        total = total + leg.qty * intrinsic
    return total


def profit_at_expiry(legs: Sequence[Leg], s_t: ArrayLike) -> NDArray[np.float64]:
    return payoff_at_expiry(legs, s_t) - net_debit(legs)


def _kinks(legs: Sequence[Leg]) -> list[float]:
    return sorted({0.0, *(leg.strike for leg in legs)})


def _upper_slope(legs: Sequence[Leg]) -> float:
    """d(profit)/dS for S beyond the highest strike (only calls contribute)."""
    return float(sum(leg.qty for leg in legs if leg.kind == "call"))


def max_profit_and_loss(legs: Sequence[Leg]) -> tuple[float, float]:
    """
    (max_profit, max_loss) per share at expiry. ``max_loss`` is returned as a
    non-positive number; ``math.inf`` / ``-math.inf`` flag unlimited outcomes.
    """
    pts = np.array(_kinks(legs))
    vals = profit_at_expiry(legs, pts)
    slope = _upper_slope(legs)
    max_p = math.inf if slope > 0 else float(vals.max())
    max_l = -math.inf if slope < 0 else float(vals.min())
    return max_p, min(max_l, 0.0)


def breakevens(legs: Sequence[Leg]) -> list[float]:
    """All expiry breakeven prices (exact, since profit is piecewise linear in S)."""
    pts = _kinks(legs)
    vals = profit_at_expiry(legs, np.array(pts))
    out: list[float] = []
    for (x0, y0), (x1, y1) in zip(zip(pts, vals), zip(pts[1:], vals[1:])):
        if y0 == 0.0 and x0 > 0:
            out.append(x0)
        elif y0 * y1 < 0:
            out.append(x0 + (x1 - x0) * (-y0) / (y1 - y0))
    # Tail beyond highest strike
    slope = _upper_slope(legs)
    x_last, y_last = pts[-1], float(vals[-1])
    if y_last == 0.0 and x_last > 0 and x_last not in out:
        out.append(x_last)
    elif slope != 0 and y_last * slope < 0:
        out.append(x_last - y_last / slope)
    return sorted(round(float(b), 6) for b in out)


def _lognormal_cdf(x: float, S: float, T: float, sigma: float, mu: float, q: float) -> float:
    if x <= 0:
        return 0.0
    if math.isinf(x):
        return 1.0
    m = math.log(S) + (mu - q - 0.5 * sigma**2) * T
    return float(ndtr((math.log(x) - m) / (sigma * math.sqrt(T))))


def probability_of_profit(
    legs: Sequence[Leg], S: float, T: float, sigma: float, mu: float, q: float = 0.0
) -> float:
    """
    P(profit > 0 at expiry) with S_T lognormal(drift ``mu``, vol ``sigma``).

    Pass ``mu = r`` and ``sigma = IV`` for the market-implied (risk-neutral) PoP, or
    a forecast drift/vol for a "real-world" estimate.
    """
    T = max(T, _MIN_T)
    edges = [0.0, *breakevens(legs), math.inf]
    prob = 0.0
    for lo, hi in zip(edges, edges[1:]):
        probe = (lo + hi) / 2 if math.isfinite(hi) else (lo * 1.5 + 1.0)
        if float(profit_at_expiry(legs, [probe])[0]) > 0:
            prob += _lognormal_cdf(hi, S, T, sigma, mu, q) - _lognormal_cdf(lo, S, T, sigma, mu, q)
    return float(np.clip(prob, 0.0, 1.0))


def _expected_intrinsic(kind: OptionKind, K: float, S: float, T: float, sigma: float, mu: float, q: float) -> float:
    """E[max(S_T-K,0)] (or put) under lognormal drift mu, undiscounted (Black-76 on forward)."""
    T = max(T, _MIN_T)
    fwd = S * math.exp((mu - q) * T)
    sd = sigma * math.sqrt(T)
    d1 = (math.log(fwd / K) + 0.5 * sd**2) / sd
    d2 = d1 - sd
    if kind == "call":
        return float(fwd * ndtr(d1) - K * ndtr(d2))
    return float(K * ndtr(-d2) - fwd * ndtr(-d1))


@dataclass(frozen=True, slots=True)
class RiskReward:
    """All values per share unless noted."""

    net_debit: float
    max_profit: float
    max_loss: float
    breakevens: list[float]
    pop_risk_neutral: float
    pop_forecast: float
    expected_value: float  # discounted E[payoff] - net_debit, under forecast vol/drift
    expected_payoff_win: float  # E[profit | profit > 0]   (for Kelly sizing)
    expected_payoff_loss: float  # E[-profit | profit <= 0] (for Kelly sizing)

    @property
    def ev_per_contract(self) -> float:
        return self.expected_value * CONTRACT_MULTIPLIER

    @property
    def max_loss_per_contract(self) -> float:
        return self.max_loss * CONTRACT_MULTIPLIER


def expected_value(
    legs: Sequence[Leg], S: float, T: float, r: float, sigma: float, mu: float, q: float = 0.0
) -> float:
    """
    Expected P&L per share: exp(-rT) * E[payoff(S_T)] - net_debit, with S_T lognormal
    (drift ``mu``, vol ``sigma``). Exact (closed form per leg).

    Under (mu=r, sigma=IV) this is ~0 before spread costs; the "edge" is the gap between
    the forecast distribution and the market-implied one, net of execution costs.
    """
    exp_payoff = sum(leg.qty * _expected_intrinsic(leg.kind, leg.strike, S, T, sigma, mu, q) for leg in legs)
    return math.exp(-r * T) * exp_payoff - net_debit(legs)


@lru_cache(maxsize=8)
def _normal_quantiles(n: int) -> NDArray[np.float64]:
    """Mid-point standard-normal quantiles (equal-probability nodes), cached."""
    out: NDArray[np.float64] = np.asarray(ndtri((np.arange(n) + 0.5) / n), dtype=float)
    out.setflags(write=False)
    return out


def conditional_win_loss(
    legs: Sequence[Leg], S: float, T: float, r: float, sigma: float, mu: float, q: float = 0.0, n: int = 4001
) -> tuple[float, float]:
    """
    (E[profit | win], E[loss | lose]) under the forecast distribution, by quadrature on a
    lognormal quantile grid. Used to turn PoP into Kelly odds ``b = win / loss``.
    """
    T = max(T, _MIN_T)
    m = math.log(S) + (mu - q - 0.5 * sigma**2) * T
    s_t = np.exp(m + sigma * math.sqrt(T) * _normal_quantiles(n))
    pnl = payoff_at_expiry(legs, s_t) * math.exp(-r * T) - net_debit(legs)
    wins, losses = pnl[pnl > 0], -pnl[pnl <= 0]
    return (float(wins.mean()) if wins.size else 0.0, float(losses.mean()) if losses.size else 0.0)


class TerminalDistribution(Protocol):
    """Distribution of S_T used for PoP / EV / Kelly. Implementations: lognormal, smile."""

    @property
    def forward(self) -> float: ...

    def cdf(self, x: float) -> float: ...
    def expected_call(self, K: float) -> float: ...  # undiscounted E[(S_T-K)+]
    def quantiles(self, n: int) -> NDArray[np.float64]: ...  # equal-probability S_T nodes


@dataclass(frozen=True, slots=True)
class LognormalTerminal:
    S: float
    T: float
    sigma: float
    mu: float
    q: float = 0.0

    @property
    def forward(self) -> float:
        return self.S * math.exp((self.mu - self.q) * max(self.T, _MIN_T))

    def cdf(self, x: float) -> float:
        return _lognormal_cdf(x, self.S, max(self.T, _MIN_T), self.sigma, self.mu, self.q)

    def expected_call(self, K: float) -> float:
        return _expected_intrinsic("call", K, self.S, self.T, self.sigma, self.mu, self.q)

    def quantiles(self, n: int) -> NDArray[np.float64]:
        T = max(self.T, _MIN_T)
        m = math.log(self.S) + (self.mu - self.q - 0.5 * self.sigma**2) * T
        return np.exp(m + self.sigma * math.sqrt(T) * _normal_quantiles(n))


def expected_leg_payoff(dist: TerminalDistribution, kind: OptionKind, K: float) -> float:
    call = dist.expected_call(K)
    # Put-call parity holds for any distribution with mean == forward.
    return call if kind == "call" else call - (dist.forward - K)


def probability_of_profit_dist(legs: Sequence[Leg], dist: TerminalDistribution) -> float:
    edges = [0.0, *breakevens(legs), math.inf]
    prob = 0.0
    for lo, hi in zip(edges, edges[1:]):
        probe = (lo + hi) / 2 if math.isfinite(hi) else (lo * 1.5 + 1.0)
        if float(profit_at_expiry(legs, [probe])[0]) > 0:
            prob += dist.cdf(hi) - dist.cdf(lo)
    return float(np.clip(prob, 0.0, 1.0))


def expected_value_dist(legs: Sequence[Leg], dist: TerminalDistribution, r: float, T: float) -> float:
    exp_payoff = sum(leg.qty * expected_leg_payoff(dist, leg.kind, leg.strike) for leg in legs)
    return math.exp(-r * max(T, 0.0)) * exp_payoff - net_debit(legs)


def conditional_win_loss_dist(
    legs: Sequence[Leg], dist: TerminalDistribution, r: float, T: float, n: int = 4001
) -> tuple[float, float]:
    s_t = dist.quantiles(n)
    pnl = payoff_at_expiry(legs, s_t) * math.exp(-r * max(T, 0.0)) - net_debit(legs)
    wins, losses = pnl[pnl > 0], -pnl[pnl <= 0]
    return (float(wins.mean()) if wins.size else 0.0, float(losses.mean()) if losses.size else 0.0)


def analyze_strategy(
    legs: Sequence[Leg],
    S: float,
    T: float,
    r: float,
    q: float,
    implied_vol: float,
    forecast_vol: float,
    forecast_drift: float | None = None,
    market_dist: TerminalDistribution | None = None,
    forecast_dist: TerminalDistribution | None = None,
) -> RiskReward:
    """
    One-stop risk/reward report for a multi-leg position.

    By default both distributions are lognormal (flat vol). Pass ``market_dist`` /
    ``forecast_dist`` (e.g. :class:`quant.smile.SmileTerminal`) to make PoP, EV and the
    Kelly inputs consistent with the volatility smile.
    """
    mu = r if forecast_drift is None else forecast_drift
    mkt = market_dist or LognormalTerminal(S, T, implied_vol, r, q)
    fc = forecast_dist or LognormalTerminal(S, T, forecast_vol, mu, q)
    max_p, max_l = max_profit_and_loss(legs)
    win, loss = conditional_win_loss_dist(legs, fc, r, T)
    return RiskReward(
        net_debit=net_debit(legs),
        max_profit=max_p,
        max_loss=max_l,
        breakevens=breakevens(legs),
        pop_risk_neutral=probability_of_profit_dist(legs, mkt),
        pop_forecast=probability_of_profit_dist(legs, fc),
        expected_value=expected_value_dist(legs, fc, r, T),
        expected_payoff_win=win,
        expected_payoff_loss=loss,
    )


def position_greeks(
    legs: Sequence[Leg], S: float, T: float, r: float, q: float = 0.0, fallback_iv: float = 0.3
) -> Greeks:
    """Per-share Greeks of one unit of the strategy (sum of legs x qty)."""
    total = Greeks.zero()
    for leg in legs:
        g = bsm_greeks(S, leg.strike, T, r, leg.iv or fallback_iv, leg.kind, q)
        total = total + g.scaled(leg.qty)
    return total


def kelly_fraction(p_win: float, win: float, loss: float) -> float:
    """
    Kelly fraction of bankroll *at risk* for a binary-approximated bet:
    f* = p - (1-p)/b with b = win/loss. Returns 0 for negative-edge bets.
    """
    if loss <= 0 or win <= 0:
        return 0.0
    b = win / loss
    return max(p_win - (1.0 - p_win) / b, 0.0)
