"""Standardized unexpected revenue (SUR), a monthly analogue of Jegadeesh & Livnat (2006).

Defined here, and committed, before it was ever computed on real data, so
its out-of-sample test is clean (unlike REV, whose out-of-sample period had
already been looked at when it was chosen).

For each stock and revenue month m (R = monthly revenue):

    u_m   = ln R_m − ln R_{m−12}                 log year-over-year growth
    μ_m   = mean(u_{m−12} … u_{m−1})             its trend over the prior year
    σ_m   = std(u_{m−12} … u_{m−1})              (at least 10 of 12 months)
    SUR_m = (u_m − μ_m) / max(σ_m, 0.02)

REV asks "is revenue growing fast?"; SUR asks "is it growing faster than this
company usually does?". A steady 30% grower has high REV but SUR near zero;
an acceleration from 0% to 15% has modest REV but high SUR. The σ floor stops
companies with very smooth revenue from dominating the ranking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..engine.context import Context

SIGMA_FLOOR = 0.02
WINDOW = 12
MIN_OBS = 10


def sur_table(revenue: pd.DataFrame) -> pd.DataFrame:
    """SUR for every stock-month of a revenue table.

    ``revenue`` needs stock_id, revenue_year, revenue_month, revenue. Months
    missing from the table break the 12-month lag (no YoY for them), so a gap
    can never pair a month with the wrong one a year earlier.
    Returns stock_id, p (month index), u, sur.
    """
    cols = ["stock_id", "p", "u", "sur"]
    if revenue.empty:
        return pd.DataFrame(columns=cols)
    df = revenue[["stock_id", "revenue_year", "revenue_month", "revenue"]].copy()
    df["stock_id"] = df["stock_id"].astype(str)
    df["p"] = df["revenue_year"].astype(int) * 12 + df["revenue_month"].astype(int) - 1
    df = df.drop_duplicates(["stock_id", "p"], keep="last")
    lv = np.log(df["revenue"].where(df["revenue"] > 0).astype(float))
    wide = pd.DataFrame({"stock_id": df["stock_id"], "p": df["p"], "lv": lv}) \
        .pivot(index="p", columns="stock_id", values="lv")
    wide = wide.reindex(range(wide.index.min(), wide.index.max() + 1))  # explicit gaps
    u = wide - wide.shift(12)
    prior = u.shift(1)
    mu = prior.rolling(WINDOW, min_periods=MIN_OBS).mean()
    sd = prior.rolling(WINDOW, min_periods=MIN_OBS).std()
    sur = (u - mu) / sd.clip(lower=SIGMA_FLOOR)
    out = pd.DataFrame({"u": u.stack(), "sur": sur.stack()}).dropna(subset=["u"])
    out = out.reset_index().rename(columns={"level_0": "p"})
    out.columns = ["p", "stock_id", "u", "sur"]
    return out[cols].sort_values(["stock_id", "p"]).reset_index(drop=True)


def sur_scores(ctx: Context, max_staleness_months: int = 2) -> pd.Series:
    """SUR of each stock's latest published month, as of the signal day."""
    rev = ctx.revenue(months=WINDOW + 13 + 1)
    if rev.empty:
        return pd.Series(dtype=float)
    t = sur_table(rev).dropna(subset=["sur"])
    if t.empty:
        return pd.Series(dtype=float)
    latest_pub = rev.assign(
        p=rev["revenue_year"].astype(int) * 12 + rev["revenue_month"].astype(int) - 1
    ).groupby(rev["stock_id"].astype(str))["p"].max()
    t = t[t["p"] == t["stock_id"].map(latest_pub)]  # the newest month only
    now_p = ctx.date.year * 12 + ctx.date.month - 1
    t = t[t["p"] >= now_p - max_staleness_months]
    return t.set_index("stock_id")["sur"].astype(float)
