from __future__ import annotations

import asyncio
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config.settings import load_settings
from data_feeds.factory import build_feeds
from research import studies
from research.collect import collect_market, constant_maturity_iv
from research.db import ResearchDB
from research.public_data import parse_fred_csv
from research.stats import (
    forward_realized_vol,
    holm,
    mean_test,
    newey_west_se,
    ols_nw,
    trailing_realized_vol,
)

CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"


def test_newey_west_widens_se_for_overlapping_data() -> None:
    rng = np.random.default_rng(0)
    iid = rng.normal(0, 1, 5000)
    overlap = pd.Series(iid).rolling(21).sum().dropna().to_numpy()  # 20/21 shared information
    naive = overlap.std(ddof=1) / math.sqrt(len(overlap))
    assert newey_west_se(overlap, 21) > 3 * naive
    assert newey_west_se(iid, 0) == pytest.approx(iid.std() / math.sqrt(len(iid)), rel=1e-3)


def test_ols_nw_recovers_slope() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=2000)
    y = 0.5 + 2.0 * x + rng.normal(size=2000)
    res = ols_nw(y, x, 5)
    assert res["slope"] == pytest.approx(2.0, abs=0.1) and res["t_nw"] > 20


def test_holm_adjustment() -> None:
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert adj["a"] == pytest.approx(0.03) and adj["b"] == pytest.approx(0.08) and adj["c"] == pytest.approx(0.5)


def test_forward_and_trailing_rv_alignment() -> None:
    closes = pd.Series(100 * np.exp(np.cumsum(np.r_[0, np.full(60, 0.01)])))
    fwd = forward_realized_vol(closes, 21)
    trail = trailing_realized_vol(closes, 21)
    assert fwd.iloc[0] == pytest.approx(0.01 * math.sqrt(252))  # uses returns t+1..t+21
    assert math.isnan(fwd.iloc[-1]) and math.isnan(trail.iloc[5]) and trail.iloc[30] == pytest.approx(fwd.iloc[0])


def test_parse_fred_csv_skips_missing() -> None:
    assert parse_fred_csv("DATE,VIXCLS\n2020-01-02,12.47\n2020-01-03,.\n2020-01-06,13.85\n") == [
        ("2020-01-02", 12.47), ("2020-01-06", 13.85)]


def test_constant_maturity_interpolates_total_variance() -> None:
    iv = constant_maturity_iv([(20 / 365, 0.20), (40 / 365, 0.30)], 30 / 365)
    assert iv == pytest.approx(math.sqrt((0.04 * 20 + 0.09 * 40) / 2 / 30))
    assert constant_maturity_iv([], 30 / 365) is None


def _index_db(tmp_path: Path, premium: float) -> ResearchDB:
    """Synthetic index data where implied vol = true vol + ``premium``."""
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2015-01-01", periods=1500)
    vol = 0.15 + 0.05 * np.sin(np.arange(1500) / 80)
    rets = rng.normal(0, vol / math.sqrt(252))
    spx = 2000 * np.exp(np.cumsum(rets))
    db = ResearchDB(tmp_path / "r.db")
    for sid, vals in (("SP500", spx), ("VIXCLS", (vol + premium) * 100), ("VXVCLS", (vol + premium + 0.01) * 100)):
        db.upsert("series", [("fred", sid, f"{d:%Y-%m-%d}", float(v)) for d, v in zip(days, vals)])
    return db


def test_vrp_study_detects_a_known_premium(tmp_path: Path) -> None:
    res = studies.vrp(_index_db(tmp_path, premium=0.03))
    assert res["mean_vrp_pts"] == pytest.approx(3.0, abs=0.6) and res["t_nw"] > 3
    cond = studies.conditional_vrp(_index_db(tmp_path / "b", premium=0.03))
    assert all("p_holm" in v for v in cond["contrasts"].values())
    timing = studies.short_vol_timing(_index_db(tmp_path / "c", premium=0.03))
    assert timing["rules"]["always"]["full"]["mean_pnl"] > 0


def test_no_premium_is_not_significant(tmp_path: Path) -> None:
    assert abs(studies.vrp(_index_db(tmp_path, premium=0.0))["t_nw"]) < 3


def test_index_studies_raise_lookup_error_on_empty_db(tmp_path: Path) -> None:
    db = ResearchDB(tmp_path / "x.db")
    for fn in studies.INDEX_STUDIES:
        with pytest.raises(LookupError):
            fn(db)


def test_collected_studies_report_insufficient_data(tmp_path: Path) -> None:
    db = ResearchDB(tmp_path / "e.db")
    assert studies.iv_rank_reversion(db)["status"] == "insufficient_data"
    assert studies.sentiment_ic(db)["status"] == "insufficient_data"
    assert studies.earnings_moves(db)["status"] == "insufficient_data"


def test_collector_writes_surface_including_constant_maturity(tmp_path: Path) -> None:
    async def go() -> None:
        s = load_settings(CONFIG)
        db = ResearchDB(tmp_path / "c.db")
        feeds = build_feeds(s)
        res = await collect_market(db, feeds, s, ["AAPL"])
        await feeds.aclose()
        assert isinstance(res["AAPL"], dict) and res["AAPL"]["surface"] > 3  # type: ignore[index]
        cm = db.frame("SELECT atm_iv FROM surface WHERE expiration='' AND dte=30")
        assert len(cm) == 1 and 0.05 < cm["atm_iv"].iloc[0] < 1.5
        skew = db.frame("SELECT put25_iv, call25_iv FROM surface WHERE expiration != ''")
        assert (skew["put25_iv"] > 0).all() and (skew["call25_iv"] > 0).all()

    asyncio.run(go())


def test_mean_test_basic() -> None:
    assert mean_test(np.ones(50) + np.random.default_rng(0).normal(0, 0.1, 50), 1).t_nw > 30
