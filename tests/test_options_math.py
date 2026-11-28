import math

import numpy as np
import pytest

from quant import options_math as om

S, K, T, R, SIG, Q = 100.0, 105.0, 0.4, 0.045, 0.28, 0.012


@pytest.mark.parametrize("k", [80.0, 100.0, 125.0])
def test_put_call_parity(k: float) -> None:
    c = om.bsm_price(S, k, T, R, SIG, "call", Q)
    p = om.bsm_price(S, k, T, R, SIG, "put", Q)
    assert c - p == pytest.approx(S * math.exp(-Q * T) - k * math.exp(-R * T), abs=1e-10)


def test_known_value() -> None:
    # Hull, Options Futures & Other Derivatives: S=42, K=40, r=10%, sigma=20%, T=0.5
    assert om.bsm_price(42, 40, 0.5, 0.10, 0.20, "call") == pytest.approx(4.7594, abs=1e-4)
    assert om.bsm_price(42, 40, 0.5, 0.10, 0.20, "put") == pytest.approx(0.8086, abs=1e-4)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind: str) -> None:
    g = om.bsm_greeks(S, K, T, R, SIG, kind, Q)  # type: ignore[arg-type]
    f = lambda **kw: float(om.bsm_price(kw.get("s", S), K, kw.get("t", T), kw.get("r", R),  # noqa: E731
                                        kw.get("v", SIG), kind, Q))  # type: ignore[arg-type]
    h = 1e-3
    assert g.delta == pytest.approx((f(s=S + h) - f(s=S - h)) / (2 * h), abs=1e-6)
    assert g.gamma == pytest.approx((f(s=S + h) - 2 * f() + f(s=S - h)) / h**2, rel=1e-3)
    assert g.vega == pytest.approx((f(v=SIG + 1e-4) - f(v=SIG - 1e-4)) / 2e-4 / 100, rel=1e-5)
    assert g.rho == pytest.approx((f(r=R + 1e-4) - f(r=R - 1e-4)) / 2e-4 / 100, rel=1e-5)
    dt = 1e-5
    assert g.theta == pytest.approx(-(f(t=T + dt) - f(t=T - dt)) / (2 * dt) / 365, rel=1e-4)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("sigma", [0.08, 0.3, 1.2])
def test_iv_round_trip(kind: str, sigma: float) -> None:
    price = float(om.bsm_price(S, K, T, R, sigma, kind, Q))  # type: ignore[arg-type]
    assert om.implied_volatility(price, S, K, T, R, kind, Q) == pytest.approx(sigma, abs=1e-6)  # type: ignore[arg-type]


def test_iv_rejects_arbitrage_violations() -> None:
    assert om.implied_volatility(0.5, 100, 80, 0.5, 0.05, "call") is None  # below intrinsic
    assert om.implied_volatility(150, 100, 80, 0.5, 0.05, "call") is None  # above spot


def test_american_fdm_matches_binomial_and_bounds() -> None:
    for kind, k in (("put", 110.0), ("put", 95.0), ("call", 100.0)):
        fdm = om.american_price_fdm(S, k, T, R, SIG, kind, Q)  # type: ignore[arg-type]
        crr = om.american_price_binomial(S, k, T, R, SIG, kind, Q, steps=2000)  # type: ignore[arg-type]
        euro = float(om.bsm_price(S, k, T, R, SIG, kind, Q))  # type: ignore[arg-type]
        assert fdm.price == pytest.approx(crr, abs=0.01)
        assert fdm.price >= euro - 1e-6
    # No dividend => American call == European call
    fdm = om.american_price_fdm(S, 100, T, R, SIG, "call", 0.0)
    assert fdm.price == pytest.approx(float(om.bsm_price(S, 100, T, R, SIG, "call", 0.0)), abs=0.01)
    assert fdm.delta == pytest.approx(om.bsm_greeks(S, 100, T, R, SIG, "call", 0.0).delta, abs=0.01)


def test_historical_vol_recovers_true_sigma() -> None:
    rng = np.random.default_rng(0)
    rets = rng.normal(0, 0.3 / math.sqrt(252), 20_000)
    closes = 100 * np.exp(np.concatenate([[0], np.cumsum(rets)]))
    assert om.historical_volatility(closes, window=20_000) == pytest.approx(0.3, rel=0.02)


def test_iv_rank_and_percentile() -> None:
    hist = [0.2, 0.25, 0.3, 0.35, 0.4]
    assert om.iv_rank(0.3, hist) == pytest.approx(50.0)
    assert om.iv_percentile(0.3, hist) == pytest.approx(40.0)
    assert om.iv_rank(0.5, hist) == 100.0


def test_vertical_spread_risk_metrics() -> None:
    legs = [om.Leg("call", 100, 1, 5.0, 0.3), om.Leg("call", 110, -1, 2.0, 0.3)]
    assert om.net_debit(legs) == pytest.approx(3.0)
    assert om.max_profit_and_loss(legs) == (pytest.approx(7.0), pytest.approx(-3.0))
    assert om.breakevens(legs) == [pytest.approx(103.0)]
    credit = [om.Leg("put", 95, -1, 3.0), om.Leg("put", 90, 1, 1.5)]
    assert om.max_profit_and_loss(credit) == (pytest.approx(1.5), pytest.approx(-3.5))
    assert om.breakevens(credit) == [pytest.approx(93.5)]
    assert om.max_profit_and_loss([om.Leg("call", 100, 1, 4.0)])[0] == math.inf


def test_pop_is_exact_lognormal_tail() -> None:
    legs = [om.Leg("call", 100, 1, 4.0)]
    pop = om.probability_of_profit(legs, S, T, SIG, R, Q)
    m = math.log(S) + (R - Q - 0.5 * SIG**2) * T
    expected = 1 - 0.5 * math.erfc(-(math.log(104) - m) / (SIG * math.sqrt(T)) / math.sqrt(2))
    assert pop == pytest.approx(expected, abs=1e-12)


def test_ev_is_zero_at_fair_price_under_risk_neutral_measure() -> None:
    fair_c = float(om.bsm_price(S, K, T, R, SIG, "call", Q))
    fair_p = float(om.bsm_price(S, 95, T, R, SIG, "put", Q))
    legs = [om.Leg("call", K, 1, fair_c), om.Leg("put", 95, -1, fair_p)]
    assert om.expected_value(legs, S, T, R, SIG, mu=R, q=Q) == pytest.approx(0.0, abs=1e-10)
    # Higher forecast vol than implied => long-vol EV turns positive
    assert om.expected_value([legs[0]], S, T, R, SIG * 1.2, mu=R, q=Q) > 0


def test_conditional_win_loss_consistent_with_ev() -> None:
    legs = [om.Leg("call", 100, 1, 6.0), om.Leg("call", 110, -1, 2.5)]
    pop = om.probability_of_profit(legs, S, T, SIG, R, Q)
    win, loss = om.conditional_win_loss(legs, S, T, R, SIG, R, Q)
    ev = om.expected_value(legs, S, T, R, SIG, R, Q)
    assert pop * win - (1 - pop) * loss == pytest.approx(ev, abs=0.02)


def test_kelly() -> None:
    assert om.kelly_fraction(0.6, 1.0, 1.0) == pytest.approx(0.2)
    assert om.kelly_fraction(0.3, 1.0, 1.0) == 0.0
