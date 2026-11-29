from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from core.schemas import Bar, OptionKind
from data_feeds.model_chain import ChainModel, model_chain
from quant import options_math as om
from quant.smile import SmileFit, SmileTerminal, fit_smile
from quant.strategies import PricedContract
from quant.vol_forecast import (
    GARCHForecaster,
    HARForecaster,
    build_forecaster,
    daily_variance_proxy,
)

S, T, R = 100.0, 0.25, 0.04


def _garch_returns(n: int, alpha: float, beta: float, vol: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vl = vol**2 / 252
    omega, s2, out = vl * (1 - alpha - beta), vl, []
    for _ in range(n):
        x = rng.normal() * math.sqrt(s2)
        out.append(x)
        s2 = omega + alpha * x * x + beta * s2
    return np.array(out)


def _bars(closes: np.ndarray) -> list[Bar]:
    d0 = date(2020, 1, 1)
    return [Bar(day=d0 + timedelta(days=i), open=c, high=c * 1.001, low=c * 0.999, close=c, volume=1)
            for i, c in enumerate(closes)]


def test_garch_recovers_parameters_and_mean_reverts() -> None:
    g = GARCHForecaster.fit(_garch_returns(4000, 0.08, 0.90, 0.30))
    assert g.alpha == pytest.approx(0.08, abs=0.03) and g.beta == pytest.approx(0.90, abs=0.04)
    assert math.sqrt(g.long_run_var * 252) == pytest.approx(0.30, rel=0.12)
    # Term structure converges monotonically toward the long-run vol
    f = [g.forecast(h) for h in (1, 20, 100, 2000)]
    lr = math.sqrt(g.long_run_var * 252)
    assert abs(f[-1] - lr) < abs(f[0] - lr)


def test_har_recovers_constant_vol() -> None:
    rng = np.random.default_rng(0)
    rv = rng.normal(0, 0.25 / math.sqrt(252), 3000) ** 2
    h = HARForecaster.fit(rv)
    for days in (1, 21, 63):
        assert h.forecast(days) == pytest.approx(0.25, rel=0.05)


def test_garman_klass_uses_range_and_falls_back_on_bad_rows() -> None:
    d0 = date(2020, 1, 1)
    good = [Bar(day=d0, open=100, high=101, low=99, close=100, volume=1),
            Bar(day=d0 + timedelta(days=1), open=100, high=102, low=98, close=101, volume=1)]
    bad = [good[0], Bar(day=d0 + timedelta(days=1), open=100, high=99, low=101, close=101, volume=1)]
    assert daily_variance_proxy(good, "garman_klass")[0] > 0
    assert daily_variance_proxy(bad, "garman_klass")[0] == pytest.approx(math.log(1.01) ** 2)


def test_build_forecaster_shrinks_to_iv_and_falls_back() -> None:
    closes = 100 * np.exp(np.cumsum(_garch_returns(600, 0.05, 0.9, 0.25)))
    f = build_forecaster(_bars(closes), atm_iv=0.40, hv=0.25, method="ensemble", shrink_to_iv=1.0,
                         hv_weight=0.5, min_obs=120)
    assert f.method_used == "ensemble" and f.forecast(30) == pytest.approx(0.40)  # full shrink == IV
    short = build_forecaster(_bars(closes[:50]), 0.40, 0.25, "garch", 0.3, 0.5, 120)
    assert short.method_used == "blend" and "unavailable" in short.note
    assert short.forecast(30) == pytest.approx(0.5 * 0.25 + 0.5 * 0.40)


def test_flat_smile_reproduces_lognormal_exactly() -> None:
    F = S * math.exp(R * T)
    d = SmileTerminal(SmileFit(F, T, 0.3**2, 0, 0, -0.5, 0.5, 10, 0), S, T, R)
    ln = om.LognormalTerminal(S, T, 0.3, R)
    for K in (80, 95, 100, 110, 125):
        assert d.cdf(K) == pytest.approx(ln.cdf(K), abs=1e-4)
        assert d.expected_call(K) == pytest.approx(ln.expected_call(K), abs=1e-9)
    assert d.quantiles(20001).mean() == pytest.approx(F, rel=1e-3)


def _priced_model_chain(skew: float) -> list[PricedContract]:
    now = datetime(2026, 1, 5, 20, tzinfo=timezone.utc)
    exp = date(2026, 4, 3)
    cm = ChainModel(skew=skew, illiquid_frac=0.0)
    T_ = (datetime(2026, 4, 3, 20, tzinfo=timezone.utc) - now).total_seconds() / 86400 / 365
    out = []
    for c in model_chain("X", exp, S, now, R, 0.30, "t", cm):
        iv = om.implied_volatility(c.mid, S, c.strike, T_, R, c.kind.value)
        if iv:
            out.append(PricedContract(c, iv, om.bsm_greeks(S, c.strike, T_, R, iv, c.kind.value).delta))
    return out


def test_smile_fit_captures_skew_and_cdf_is_monotone() -> None:
    priced = _priced_model_chain(skew=-0.9)
    fit = fit_smile(priced, S, T, R, 0.0)
    assert fit is not None and fit.b < 0 and fit.rmse_vol < 0.02  # downward skew recovered
    d = SmileTerminal(fit, S, T, R)
    grid = np.linspace(50, 160, 400)
    cdf = np.array([d.cdf(k) for k in grid])
    assert np.all(np.diff(cdf) >= -1e-12) and cdf[0] < 0.01 and cdf[-1] > 0.99
    # Fair-priced spread under the market smile has ~zero EV
    put95 = next(p for p in priced if p.strike == 95 and p.contract.kind is OptionKind.PUT)
    put90 = next(p for p in priced if p.strike == 90 and p.contract.kind is OptionKind.PUT)
    legs = [om.Leg("put", 95, -1, put95.contract.mid, put95.iv), om.Leg("put", 90, 1, put90.contract.mid, put90.iv)]
    assert abs(om.expected_value_dist(legs, d, R, T)) < 0.05


def test_too_few_quotes_returns_none() -> None:
    assert fit_smile(_priced_model_chain(-0.9)[:3], S, T, R, 0.0) is None
