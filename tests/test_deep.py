"""Deep study on synthetic data: fast revenue growers earn more, nothing else matters."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from twbt.data.query import Data
from twbt.research.deep import DeepConfig, capacity, factor_returns, run_deep, save
from twbt.research.stats import nw_lags

N = 160


@pytest.fixture(scope="module")
def deep_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("deep")
    rng = np.random.default_rng(21)
    days = pd.bdate_range("2015-01-02", "2023-12-29")
    ids = [str(1101 + i) for i in range(N)]
    growth = rng.normal(0.05, 0.25, N)              # persistent revenue growth
    drift = 0.0002 + growth * 0.002                 # faster growers earn more
    close = 50 * np.exp(np.cumsum(drift + rng.normal(0, 0.015, (len(days), N)), axis=0))
    bench = 50 * np.exp(np.cumsum(0.0004 + rng.normal(0, 0.01, len(days))))
    shares = np.exp(rng.uniform(np.log(1e7), np.log(1e9), N))   # size unrelated to returns
    pb = np.exp(rng.normal(0.3, 0.5, N))
    frames, val, flows, sh = [], [], [], []
    for j, sid in enumerate(ids + ["0050"]):
        c = close[:, j] if sid != "0050" else bench
        frames.append(pd.DataFrame({"date": days, "stock_id": sid, "open": c, "high": c,
                                    "low": c, "close": c, "volume": 100_000,
                                    "value": 5e7 * (1 + j % 7), "has_quote": True}))
        if sid == "0050":
            continue
        val.append(pd.DataFrame({"date": days, "stock_id": sid, "pe": pb[j] * 10, "pb": pb[j],
                                 "dividend_yield": 3.0}))
        flows.append(pd.DataFrame({"date": days, "stock_id": sid,
                                   "foreign_net": rng.normal(0, 1000, len(days)),
                                   "trust_net": 0.0}))
        sh.append({"date": days[0], "stock_id": sid, "shares": shares[j]})
    months = pd.period_range("2013-01", "2023-11", freq="M")
    rev = []
    for j, sid in enumerate(ids):
        lvl = 1e8 * np.exp(np.cumsum(np.full(len(months), np.log1p(growth[j]) / 12)
                                     + rng.normal(0, 0.05, len(months))))
        for p, v in zip(months, lvl, strict=True):
            rev.append({"stock_id": sid, "period": str(p), "revenue_year": p.year,
                        "revenue_month": p.month, "revenue": int(max(v, 1)),
                        "available_date": p.to_timestamp() + pd.DateOffset(months=1, days=10)})
    clean = root / "clean"
    clean.mkdir()
    pd.DataFrame({"stock_id": ids, "stock_name": ids,
                  "industry": ["電子工業" if j % 2 else "食品工業" for j in range(N)],
                  "market": "twse", "delisted_date": pd.NaT}).to_parquet(clean / "universe.parquet")
    pd.DataFrame({"date": days}).to_parquet(clean / "trading_days.parquet")
    pd.concat(frames, ignore_index=True).to_parquet(clean / "prices.parquet")
    pd.DataFrame(rev).to_parquet(clean / "revenue.parquet")
    pd.DataFrame({"date": pd.to_datetime([]), "stock_id": [], "kind": [], "detail": [],
                  "before_price": [], "reference_price": [], "factor": []}).astype(
        {"stock_id": str, "kind": str, "detail": str, "before_price": float,
         "reference_price": float, "factor": float}).to_parquet(
        clean / "corporate_actions.parquet")
    pd.concat(val, ignore_index=True).to_parquet(clean / "valuation.parquet")
    pd.concat(flows, ignore_index=True).to_parquet(clean / "flows.parquet")
    pd.DataFrame(sh).to_parquet(clean / "shares.parquet")
    return root


@pytest.fixture(scope="module")
def deep(deep_dir):
    cfg = DeepConfig(start="2017-01-01", split="2021-01-01", end="2023-12-29", min_avg_value=0,
                     portfolio_n=15, horizons=6, event_window=(-10, 30))
    res = run_deep(Data(deep_dir), cfg, log=lambda m: None)
    numbers = save(res, deep_dir / "out")
    return res, numbers, deep_dir / "out"


def test_true_signal_found_and_controls_do_not_kill_it(deep):
    _, n, _ = deep
    # shares are only published once, years before the window: carried in
    assert n["coverage"]["mcap"] == pytest.approx(1.0)
    assert n["spreads"]["REV"]["spread"]["full"]["mean"] > 0
    assert n["spreads"]["REV"]["spread"]["full"]["t"] > 2.5
    fm = n["fama_macbeth"]
    assert fm["rev_only"]["REV"]["full"]["t"] > 2.5
    assert fm["rev_controls"]["REV"]["full"]["t"] > 2.5
    assert abs(fm["rev_controls"]["SIZE"]["full"]["t"]) < 2.5   # size is noise here
    assert n["alphas"]["REV_spread"]["full"]["alpha_annual"] > 0


def test_decay_and_dsr_are_well_formed(deep):
    _, n, _ = deep
    assert [r["h"] for r in n["decay"]["REV"]] == list(range(1, 7))
    assert n["decay"]["REV"][0]["ic"] > 0
    dsr = n["multiple_testing"]["dsr"]
    assert set(dsr) == {"13", "50", "100"}
    assert dsr["13"]["sr0"] < dsr["100"]["sr0"] and dsr["13"]["dsr"] >= dsr["100"]["dsr"]
    assert set(n["multiple_testing"]["dsr_sur"]) == set(dsr)
    assert n["capacity_sur"]["levels"] and 0 <= n["multiple_testing"]["sur_oos_psr"] <= 1
    lag = n["nw_lag_sensitivity"]
    assert all(len(v) == len(lag["lags"]) for v in lag["rows"].values())


def test_event_study_shapes(deep):
    _, n, _ = deep
    ev = n["event_study"]
    assert ev["events"] > 1000
    assert len(ev["by"]["sur"]["paths"]["spread"]) == len(ev["offsets"]) == 41
    assert ev["by"]["u"]["windows"]["post20"]["months"] > 30


def test_capacity_follows_square_root_law(deep):
    _, n, _ = deep
    lv = n["capacity"]["levels"]
    drags = [r["drag_k1.0"] for r in lv]
    assert all(b > a for a, b in zip(drags, drags[1:], strict=False))
    # per-NT$ cost ∝ sqrt(Q): tripling AUM multiplies the drag by sqrt(3)
    assert drags[1] / drags[0] == pytest.approx(np.sqrt(3), rel=1e-6)


def test_capacity_breakeven_interpolates():
    class R:
        trades = pd.DataFrame({"date": pd.to_datetime(["2020-01-02"] * 2), "side": "buy",
                               "stock_id": ["A", "B"], "value": [1e5, 1e5]})
        equity = pd.Series([1e6, 1e6], index=pd.to_datetime(["2020-01-01", "2021-01-01"]))

    class M:
        dates = pd.bdate_range("2019-01-01", "2020-12-31")
        col = {"A": 0, "B": 1}
        tri = np.cumprod(1 + np.random.default_rng(0).normal(0, 0.02, (len(dates), 2)), axis=0)
        close = tri
        value = np.full((len(dates), 2), 1e6)

    out = capacity(R, M, 1e6, (1e6, 1e8, 1e10), (1.0,), gross_excess=0.05)
    ys = [r["net_excess_k1.0"] for r in out["levels"]]
    be = out["breakeven_k1.0"]
    assert ys[0] > 0 > ys[-1] and 1e6 < be < 1e10


def test_factor_returns_known_answer():
    # two months; SMB = small minus big, HML = high B/M minus low, MKT value-weighted
    rows = []
    for k in range(2):
        for i in range(100):
            small, cheap = i < 50, i % 2 == 0
            rows.append({"k": k, "date": pd.Timestamp(2020, 1 + k, 11),
                         "mcap": 1.0 if small else 9.0,
                         "BM": (2.0 if cheap else 0.5) + (i % 50) / 1000,
                         "MOM": float(i % 3),
                         "ret1": 0.01 * small + 0.02 * cheap})
    f = factor_returns(pd.DataFrame(rows))
    assert f["SMB"].iloc[0] == pytest.approx(0.01)
    assert f["HML"].iloc[0] == pytest.approx(0.02)
    # weights 50×1 + 50×9 = 500; Σ w·r = (50·0.01 + 25·0.02) + 9·25·0.02 = 5.5
    assert f["MKT"].iloc[0] == pytest.approx(5.5 / 500)
    assert nw_lags(170) == 4


def test_report_has_no_missing_numbers(deep):
    _, n, out = deep
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    assert re.search(r"\bnan\b", text, re.I) is None and "None" not in text
    for png in ("event_car", "ic_decay", "factors", "capacity", "equity"):
        assert (out / f"{png}.png").stat().st_size > 10_000
    raw = (out / "results.json").read_text()
    assert "NaN" not in raw and "Infinity" not in raw
    assert json.loads(raw)["selected"] == "COMBO"
