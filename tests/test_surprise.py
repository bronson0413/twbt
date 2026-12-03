import numpy as np
import pandas as pd
import pytest

from twbt.strategies.surprise import sur_table


def _rev(sid, values, start="2020-01"):
    months = pd.period_range(start, periods=len(values), freq="M")
    return pd.DataFrame({"stock_id": sid, "revenue_year": months.year,
                         "revenue_month": months.month, "revenue": values})


def test_steady_grower_has_small_surprise_accelerator_large():
    # 30%/yr steady growth for 3 years, with ±1% noise so the trend has a spread
    rng = np.random.default_rng(0)
    steady = 100 * 1.3 ** (np.arange(37) / 12) * (1 + rng.normal(0, 0.01, 37))
    flat = 100 * (1 + rng.normal(0, 0.01, 37))
    accel = flat.copy()
    accel[-1] *= 1.15                            # last month suddenly +15% vs flat history
    t = sur_table(pd.concat([_rev("S", steady), _rev("A", accel)]))
    last = t[t["p"] == t["p"].max()].set_index("stock_id")
    assert last.loc["S", "u"] == pytest.approx(np.log(1.3), abs=0.03)
    assert abs(last.loc["S", "sur"]) < 2           # growth is fast but as usual
    assert last.loc["A", "sur"] > 5                # growth is modest but unusual


def test_missing_month_breaks_the_lag():
    vals = list(100 * np.ones(30))
    df = _rev("X", vals).drop(index=12)            # 2021-01 missing
    p = set(sur_table(df)["p"])
    jan21, jan22, feb22 = 2021 * 12, 2022 * 12, 2022 * 12 + 1
    assert jan21 not in p                          # no revenue that month
    assert jan22 not in p                          # its base (2021-01) is missing
    assert feb22 in p


def test_floor_limits_tiny_sigma():
    vals = [100.0] * 36 + [101.0]                  # perfectly flat then +1%
    t = sur_table(_rev("F", vals))
    s = t.dropna(subset=["sur"]).iloc[-1]["sur"]
    assert s == pytest.approx(np.log(1.01) / 0.02, rel=1e-3)
