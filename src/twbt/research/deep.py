"""Deep study: does the revenue signal survive the checks a quant researcher would run?

Everything here is computed on one monthly panel built point-in-time:

* signal day t_k: the first trading day on or after the 11th of each month;
  characteristics use only data public at its close;
* returns are measured from the close of t_k + 1 (one trading day of
  implementation lag) to the close of t_{k+1} + 1 — slightly conservative
  compared with the backtests, which buy at the open of t_k + 1.

Analyses
--------
1. Event study around each revenue release (day 0 = first day the number may
   be used): is there drift *after* it is public, or is it all priced before?
2. Signal decay: rank IC of each signal with the return h = 1…12 months later.
3. Fama-MacBeth regressions with Newey-West t-stats: does revenue growth
   predict returns after controlling for size, value, momentum and volatility?
4. Taiwan factor model built from the same data (MKT, SMB, HML, UMD, 2×3
   sorts, value-weighted): alpha of the long-short spreads and of the
   tradable portfolio.
5. Multiple testing: Deflated Sharpe Ratio over every signal tried.
6. Capacity: square-root market impact on the portfolio's actual trades.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.query import Data
from ..engine import BacktestConfig, CostModel, MarketData, Result, run_backtest
from ..engine.context import Context
from ..engine.costs import ZERO_COST
from ..engine.schedule import monthly_on_or_after
from ..strategies import (
    buy_and_hold,
    eligible,
    equal_weight,
    inst_scores,
    lowvol_scores,
    momentum_scores,
    quality_scores,
    rank_combo,
    revenue_scores,
    top_n,
    value_scores,
    yield_scores,
)
from ..strategies.revenue_momentum import DEFAULT_EXCLUDED_INDUSTRIES
from ..strategies.surprise import sur_scores, sur_table
from .stats import deflated_sharpe, nw_lags, nw_t, ols_hac, probabilistic_sharpe
from .study import active_stats, curve_stats, split_curve

BENCHMARK = "0050"
MONTHS = 12
LAG_GRID = (0, 2, 4, 6, 12)

# Signals evaluated as candidates anywhere in this project (the multiple-testing
# family). Controls (SIZE, BM, VOL) are not candidates.
TRIALS = ("REV", "REV_MEAN", "REV_CONSEC", "MOM", "COMBO", "VALUE", "QUALITY", "YIELD",
          "LOWVOL", "INST", "QV", "ALL", "SUR")
CONTROLS = ("SIZE", "BM", "MOM", "VOL")


@dataclass
class DeepConfig:
    start: str = "2012-01-01"
    end: str | None = None
    split: str = "2023-01-01"
    min_avg_value: float = 10_000_000
    rebalance_day: int = 11
    groups: int = 5
    horizons: int = 12
    event_window: tuple[int, int] = (-20, 60)
    event_groups: int = 10
    portfolio_n: int = 30
    capital: float = 250_000
    selected: str = "COMBO"  # chosen by the first study's in-sample rule
    costs: CostModel = field(
        default_factory=lambda: CostModel(commission_discount=0.28, min_commission=20,
                                          slippage=0.001))
    impact_k: tuple[float, ...] = (0.5, 1.0)
    aum: tuple[float, ...] = (1e6, 3e6, 1e7, 3e7, 1e8, 3e8, 1e9, 3e9, 1e10)
    # Unrecorded exploration (ideas looked at but not logged) is covered by
    # reporting the DSR for these larger trial counts as well.
    trial_sensitivity: tuple[int, ...] = (50, 100)


# -- signals --------------------------------------------------------------------


def scorers() -> dict[str, Callable[[Context], pd.Series]]:
    def rev(ctx):
        return revenue_scores(ctx, months=3, method="sum")

    def mom(ctx):
        return momentum_scores(ctx, lookback=252, skip=21)

    def size(ctx):
        return np.log(ctx.market_cap())

    def bm(ctx):
        return 1 / ctx.valuation("pb")

    def vol(ctx):
        return -lowvol_scores(ctx)

    return {
        "REV": rev,
        "REV_MEAN": lambda c: revenue_scores(c, months=3, method="mean"),
        "REV_CONSEC": lambda c: revenue_scores(c, months=3, method="sum", min_consecutive=3),
        "MOM": mom,
        "COMBO": rank_combo([rev, mom]),
        "VALUE": value_scores,
        "QUALITY": quality_scores,
        "YIELD": yield_scores,
        "LOWVOL": lowvol_scores,
        "INST": inst_scores,
        "QV": rank_combo([quality_scores, value_scores]),
        "ALL": rank_combo([rev, mom, value_scores, quality_scores, lowvol_scores, inst_scores]),
        "SUR": sur_scores,
        "SIZE": size,
        "BM": bm,
        "VOL": vol,
    }


# -- panel ------------------------------------------------------------------------


def signal_days(market: MarketData, schedule) -> list[int]:
    """Signal-day indices that leave room for a next-day entry."""
    n = len(market.dates)
    return sorted({t for t in (market.index_of(d) for d in schedule) if t + 1 < n})


def build_panel(market: MarketData, ts: list[int], universe: Callable[[Context], list[str]],
                funcs: dict[str, Callable[[Context], pd.Series]], horizons: int,
                log: Callable[[str], None] = lambda m: None) -> pd.DataFrame:
    """One row per (signal day, eligible stock): characteristics and monthly returns.

    ``ret{h}`` is the return over the h-th month after formation, so the
    horizons do not overlap.
    """
    tri = market.tri
    entry = [t + 1 for t in ts]
    # monthly total return between consecutive entry points, [k, stock]
    rets = tri[entry[1:]] / tri[entry[:-1]] - 1
    frames = []
    for k, t in enumerate(ts):
        if k % 24 == 0:
            log(f"panel {market.dates[t].date()} ({k + 1}/{len(ts)})")
        ctx = Context(market, t)
        ok = universe(ctx)
        if not ok:
            continue
        df = pd.DataFrame(index=pd.Index(ok, name="stock_id"))
        for name, f in funcs.items():
            df[name] = f(ctx).reindex(ok)
        df["mcap"] = ctx.market_cap().reindex(ok)
        df["industry"] = ctx.industry().reindex(ok).fillna("")
        cols = [market.col[s] for s in ok]
        for h in range(1, horizons + 1):
            j = k + h - 1
            df[f"ret{h}"] = rets[j, cols] if j < len(rets) else np.nan
        df["k"] = k
        df["date"] = market.dates[t]
        frames.append(df.reset_index())
    return pd.concat(frames, ignore_index=True)


def _rank01(x: pd.Series) -> pd.Series:
    """Cross-sectional rank scaled to [-0.5, 0.5]."""
    r = x.rank(method="average")
    n = r.notna().sum()
    return (r - 1) / (n - 1) - 0.5 if n > 1 else r * np.nan


# -- 1. spreads and decay ----------------------------------------------------------


def spreads(panel: pd.DataFrame, col: str, groups: int, min_stocks: int = 50) -> pd.DataFrame:
    """Per month: equal-weight return of each score group, top − bottom, and rank IC."""
    rows = []
    for (_k, date), g in panel.groupby(["k", "date"], sort=True):
        g = g[[col, "ret1"]].dropna()
        if len(g) < min_stocks:
            continue
        b = pd.qcut(g[col].rank(method="first"), groups, labels=False) + 1
        m = g["ret1"].groupby(b).mean()
        row = {f"Q{int(i)}": float(v) for i, v in m.items()}
        row.update(date=date, spread=row[f"Q{groups}"] - row["Q1"],
                   ic=float(g[col].rank().corr(g["ret1"].rank())), n=len(g))
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


def ic_decay(panel: pd.DataFrame, col: str, horizons: int) -> list[dict]:
    out = []
    for h in range(1, horizons + 1):
        ics = []
        for _, g in panel.groupby("k"):
            g = g[[col, f"ret{h}"]].dropna()
            if len(g) >= 50:
                ics.append(g[col].rank().corr(g[f"ret{h}"].rank()))
        x = np.asarray(ics)
        out.append({"h": h, "ic": float(np.nanmean(x)) if len(x) else np.nan,
                    "t": nw_t(x), "months": len(x)})
    return out


def _period_stats(s: pd.Series, split: pd.Timestamp) -> dict:
    def one(x):
        x = x.dropna()
        return {"mean": float(x.mean()) if len(x) else np.nan, "t": nw_t(x.to_numpy()),
                "months": len(x)}
    return {"full": one(s), "is": one(s[s.index < split]), "oos": one(s[s.index >= split])}


# -- 2. Fama-MacBeth -------------------------------------------------------------------


def fama_macbeth(panel: pd.DataFrame, xs: list[str], industry_fe: bool = False,
                 min_stocks: int = 50) -> pd.DataFrame:
    """Monthly cross-sectional OLS of next-month return on rank-scaled characteristics.

    A coefficient is the return difference between the highest- and the
    lowest-ranked stock on that characteristic, holding the others fixed.
    Returns one row of coefficients per month.
    """
    rows = []
    for (_k, date), g in panel.groupby(["k", "date"], sort=True):
        g = g[[*xs, "ret1", "industry"]].dropna(subset=[*xs, "ret1"])
        if len(g) < min_stocks:
            continue
        X = pd.DataFrame({c: _rank01(g[c]) for c in xs})
        y = g["ret1"].astype(float)
        if industry_fe:
            ind = g["industry"]
            X = X - X.groupby(ind).transform("mean")
            y = y - y.groupby(ind).transform("mean")
            A = X.to_numpy()
        else:
            A = np.column_stack([np.ones(len(X)), X.to_numpy()])
        beta, *_ = np.linalg.lstsq(A, y.to_numpy(), rcond=None)
        coefs = beta if industry_fe else beta[1:]
        rows.append({"date": date, "n": len(g), **dict(zip(xs, coefs, strict=True))})
    return pd.DataFrame(rows).set_index("date")


def fm_summary(coefs: pd.DataFrame, xs: list[str], split: pd.Timestamp) -> dict:
    lags = nw_lags(len(coefs))
    out = {"lags": lags, "months": len(coefs), "avg_n": float(coefs["n"].mean())}
    for c in xs:
        out[c] = _period_stats(coefs[c], split)
    return out


# -- 3. factor model -----------------------------------------------------------------------


def _vw(ret: pd.Series, w: pd.Series) -> float:
    ok = ret.notna() & w.notna() & (w > 0)
    return float((ret[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else np.nan


def factor_returns(panel: pd.DataFrame, min_stocks: int = 50) -> pd.DataFrame:
    """Monthly MKT, SMB, HML, UMD from 2×3 value-weighted sorts (Fama-French style).

    Size breakpoint: universe median market value. B/M and momentum
    breakpoints: 30th / 70th percentiles. Rebalanced monthly with
    point-in-time data. MKT is the value-weighted universe return (no
    risk-free rate is subtracted; see the report's notes).
    """
    rows = []
    for (_k, date), g in panel.groupby(["k", "date"], sort=True):
        g = g.dropna(subset=["mcap", "ret1"])
        if len(g) < min_stocks:
            continue
        big = g["mcap"] > g["mcap"].median()
        row = {"date": date, "MKT": _vw(g["ret1"], g["mcap"])}
        for name, col in (("HML", "BM"), ("UMD", "MOM")):
            h = g.dropna(subset=[col])
            if col == "BM":
                h = h[h["BM"] > 0]  # negative book value has no meaningful B/M
            if len(h) < min_stocks:
                row[name] = np.nan
                continue
            lo, hi = h[col].quantile([0.3, 0.7])
            b = big[h.index]
            port = {}
            for sz, mask in (("S", ~b), ("B", b)):
                for bucket, sel in (("L", h[col] <= lo), ("H", h[col] >= hi),
                                    ("M", (h[col] > lo) & (h[col] < hi))):
                    x = h[mask & sel]
                    port[sz + bucket] = _vw(x["ret1"], x["mcap"])
            row[name] = (port["SH"] + port["BH"]) / 2 - (port["SL"] + port["BL"]) / 2
            if name == "HML":
                row["SMB"] = (np.mean([port["SL"], port["SM"], port["SH"]])
                              - np.mean([port["BL"], port["BM"], port["BH"]]))
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")[["MKT", "SMB", "HML", "UMD"]]


def alpha_regression(y: pd.Series, factors: pd.DataFrame, split: pd.Timestamp) -> dict:
    """Regress monthly returns on the factors; annualized alpha with Newey-West t."""
    df = pd.concat([y.rename("y"), factors], axis=1, join="inner").dropna()
    out = {}
    for label, d in (("full", df), ("is", df[df.index < split]), ("oos", df[df.index >= split])):
        if len(d) < 12:
            out[label] = None
            continue
        res = ols_hac(d["y"].to_numpy(), d[factors.columns].to_numpy(), list(factors.columns))
        r = res.as_dict()
        r["alpha_annual"] = float(res.params[0] * MONTHS)
        r["months"] = len(d)
        out[label] = r
    return out


# -- 4. event study ---------------------------------------------------------------------------


def event_study(market: MarketData, revenue: pd.DataFrame, start, end, min_avg_value: float,
                window: tuple[int, int], groups: int,
                excluded: tuple[str, ...] = DEFAULT_EXCLUDED_INDUSTRIES) -> dict:
    """Market-adjusted cumulative abnormal returns around each revenue release.

    Day 0 is the revenue's ``available_date`` (the first close at which a
    systematic strategy may use it; most companies publish a few days
    earlier). Each month's releases are sorted into ``groups`` by SUR and,
    separately, by single-month YoY growth.
    """
    lo, hi = window
    tri = market.tri
    close = market.close
    n_days = len(market.dates)
    quoted = ~np.isnan(close)
    r = np.zeros_like(tri)
    r[1:] = tri[1:] / tri[:-1] - 1
    in_uni = np.array([s in market.universe_ids for s in market.ids])
    live = quoted & np.vstack([np.zeros((1, quoted.shape[1]), bool), quoted[:-1]]) & in_uni
    mkt = np.where(live, r, np.nan)
    with np.errstate(invalid="ignore"):
        m = np.nanmean(mkt, axis=1)
    ar = r - m[:, None]
    adv = pd.DataFrame(market.value).rolling(20, min_periods=15).mean().shift(1).to_numpy()

    st = sur_table(revenue)
    rv = revenue[["stock_id", "revenue_year", "revenue_month", "available_date"]].copy()
    rv["stock_id"] = rv["stock_id"].astype(str)
    rv["p"] = rv["revenue_year"].astype(int) * 12 + rv["revenue_month"].astype(int) - 1
    ev = st.merge(rv[["stock_id", "p", "available_date"]], on=["stock_id", "p"])
    ev = ev[(ev["available_date"] >= pd.Timestamp(start))
            & (ev["available_date"] <= pd.Timestamp(end))]
    ev = ev[ev["stock_id"].isin(market.universe_ids) & ev["stock_id"].isin(market.col)]
    banned = {s for s, ind in market.industry.items() if any(b in (ind or "") for b in excluded)}
    ev = ev[~ev["stock_id"].isin(banned)]
    ev["t0"] = market.dates.searchsorted(pd.to_datetime(ev["available_date"]).to_numpy())
    ev["col"] = ev["stock_id"].map(market.col)
    ev = ev[(ev["t0"] + lo - 1 >= 0) & (ev["t0"] + hi < n_days)]
    t0, col = ev["t0"].to_numpy(), ev["col"].to_numpy().astype(int)
    ok = (adv[t0, col] >= min_avg_value) & quoted[t0 - 1, col]
    ok &= t0 >= market.first_quote[col] + 252  # a year of trading history
    ok &= market.delist_idx[col] > t0 + hi
    ev = ev[ok].reset_index(drop=True)
    t0, col = ev["t0"].to_numpy(), ev["col"].to_numpy().astype(int)
    offsets = np.arange(lo, hi + 1)
    paths = np.cumsum(ar[t0[:, None] + offsets[None, :], col[:, None]], axis=1)
    rel = {d: i for i, d in enumerate(offsets)}

    out = {"events": int(len(ev)), "window": [lo, hi], "offsets": offsets.tolist(), "by": {}}
    for key in ("sur", "u"):
        e = ev.dropna(subset=[key])
        idx = e.index.to_numpy()
        grp = e.groupby("p")[key].transform(
            lambda x: pd.qcut(x.rank(method="first"), groups, labels=False) + 1
            if len(x) >= groups * 5 else np.nan)
        keep = grp.notna().to_numpy()
        idx, grp = idx[keep], grp[keep].astype(int).to_numpy()
        p = e["p"].to_numpy()[keep]
        car = paths[idx]
        res = {"events": int(len(idx)), "paths": {}, "windows": {}}
        for gidx in (1, groups):
            res["paths"][str(gidx)] = car[grp == gidx].mean(axis=0).tolist()
        res["paths"]["spread"] = (np.array(res["paths"][str(groups)])
                                  - np.array(res["paths"]["1"])).tolist()
        for name, (a, b) in {"pre": (lo, 0), "post20": (1, 20), "post60": (1, hi)}.items():
            # CAR over [a, b] = path(b) − path(a − 1)
            start_col = rel.get(a - 1)
            w = car[:, rel[b]] - (car[:, start_col] if start_col is not None else 0)
            df = pd.DataFrame({"p": p, "g": grp, "w": w})
            by_month = df.pivot_table(index="p", columns="g", values="w", aggfunc="mean")
            spread = (by_month[groups] - by_month[1]).dropna()
            res["windows"][name] = {
                "top": float(df.loc[df["g"] == groups, "w"].mean()),
                "bottom": float(df.loc[df["g"] == 1, "w"].mean()),
                "spread": float(spread.mean()), "t": nw_t(spread.to_numpy()),
                "months": int(len(spread)),
                "by_group": [float(df.loc[df["g"] == i, "w"].mean())
                             for i in range(1, groups + 1)],
            }
        out["by"][key] = res
    return out


# -- 5. capacity -------------------------------------------------------------------------


def capacity(result: Result, market: MarketData, base_capital: float, aum: tuple[float, ...],
             ks: tuple[float, ...], gross_excess: float) -> dict:
    """Extra cost of square-root market impact if the portfolio were scaled up.

    impact per trade = k · σ_daily · sqrt(Q / ADV) · Q, with Q the trade value
    scaled to the AUM, ADV the 20-day average traded value and σ the 60-day
    volatility of daily returns, both measured before the trade. This is on
    top of the costs already in the backtest (commission, tax, 0.1% slippage).
    """
    tr = result.trades[result.trades["side"].isin(["buy", "sell"])].copy()
    if tr.empty:
        return {"levels": [], "trades": 0}
    tri = market.tri
    r = np.full_like(tri, np.nan)
    r[1:] = tri[1:] / tri[:-1] - 1
    r[np.isnan(market.close)] = np.nan
    sigma = pd.DataFrame(r).rolling(60, min_periods=40).std().shift(1).to_numpy()
    adv = pd.DataFrame(market.value).rolling(20, min_periods=15).mean().shift(1).to_numpy()
    t = market.dates.searchsorted(pd.to_datetime(tr["date"]).to_numpy())
    c = tr["stock_id"].map(market.col).to_numpy().astype(int)
    q0 = tr["value"].abs().to_numpy()
    a, s = adv[t, c], sigma[t, c]
    ok = np.isfinite(a) & np.isfinite(s) & (a > 0)
    q0, a, s = q0[ok], a[ok], s[ok]
    eq = result.equity
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    avg_equity = float(eq.mean())
    levels = []
    for level in aum:
        scale = level / base_capital
        q = q0 * scale
        part = q / a
        row = {"aum": level, "median_participation": float(np.median(part)),
               "share_over_10pct_adv": float((part > 0.10).mean())}
        for k in ks:
            drag = (k * s * np.sqrt(part) * q).sum() / (avg_equity * scale) / years
            row[f"drag_k{k}"] = float(drag)
            row[f"net_excess_k{k}"] = float(gross_excess - drag)
        levels.append(row)
    out = {"levels": levels, "trades": int(ok.sum()), "gross_excess": gross_excess}
    for k in ks:
        xs = np.array([lv["aum"] for lv in levels])
        ys = np.array([lv[f"net_excess_k{k}"] for lv in levels])
        cross = np.nonzero((ys[:-1] > 0) & (ys[1:] <= 0))[0]
        if gross_excess <= 0:
            out[f"breakeven_k{k}"] = None
        elif len(cross):
            i = cross[0]  # log-linear interpolation between the bracketing levels
            f = ys[i] / (ys[i] - ys[i + 1])
            out[f"breakeven_k{k}"] = float(np.exp(np.log(xs[i]) + f * np.log(xs[i + 1] / xs[i])))
        else:
            out[f"breakeven_k{k}"] = float("inf") if ys[-1] > 0 else float(xs[0])
    return out


# -- run ---------------------------------------------------------------------------------


@dataclass
class DeepResult:
    cfg: DeepConfig
    numbers: dict
    panel: pd.DataFrame
    spreads: dict[str, pd.DataFrame]
    factors: pd.DataFrame
    portfolios: dict[str, Result]


def monthly_from_equity(eq: pd.Series, entry: list[pd.Timestamp],
                        labels: list[pd.Timestamp]) -> pd.Series:
    """Equity returns between consecutive entry dates, labelled like the panel.

    ``labels[k]`` (the signal day) names the month that starts at ``entry[k]``,
    so portfolio months line up with factor and spread months.
    """
    v = eq.reindex(pd.DatetimeIndex(entry), method="ffill").to_numpy()
    r = v[1:] / v[:-1] - 1
    return pd.Series(r, index=pd.DatetimeIndex(labels[: len(r)])).dropna()


def run_deep(data: Data, cfg: DeepConfig, log: Callable[[str], None] = print) -> DeepResult:
    if not data.has("shares"):
        raise RuntimeError("clean 層沒有 shares（發行股數），請先下載 TaiwanStockShareholding")
    end = cfg.end or str(data.sql("SELECT MAX(date) AS d FROM prices")["d"].iloc[0].date())
    split = pd.Timestamp(cfg.split)
    log(f"loading market data {cfg.start} ~ {end}")
    market = MarketData.from_data(data, cfg.start, end, benchmarks=(BENCHMARK,))
    days = market.dates[(market.dates >= pd.Timestamp(cfg.start))
                        & (market.dates <= pd.Timestamp(end))]
    schedule = monthly_on_or_after(days, cfg.rebalance_day)
    ts = signal_days(market, schedule)

    def universe(ctx):
        return eligible(ctx, cfg.min_avg_value)

    funcs = scorers()
    panel = build_panel(market, ts, universe, funcs, cfg.horizons, log)
    log(f"panel: {len(panel):,} stock-months, {panel['k'].nunique()} months")

    numbers: dict = {"start": cfg.start, "end": str(market.dates[-1].date()), "split": cfg.split,
                     "selected": cfg.selected, "portfolio_n": cfg.portfolio_n,
                     "capital": cfg.capital, "min_avg_value": cfg.min_avg_value,
                     "months": int(panel["k"].nunique()),
                     "avg_stocks": float(panel.groupby("k").size().mean()),
                     "coverage": {c: float(panel[c].notna().mean()) for c in funcs} | {
                         "mcap": float(panel["mcap"].notna().mean())}}

    # spreads, decay, correlations
    sp = {name: spreads(panel, name, cfg.groups) for name in (*TRIALS, "SIZE", "BM", "VOL")}
    numbers["spreads"] = {}
    for name, s in sp.items():
        q = {f"Q{i}": _period_stats(s[f"Q{i}"], split) for i in range(1, cfg.groups + 1)}
        numbers["spreads"][name] = {"spread": _period_stats(s["spread"], split),
                                    "ic": _period_stats(s["ic"], split), "quintiles": q,
                                    "sr_monthly": float(s["spread"].mean() / s["spread"].std())}
    log("signal decay")
    numbers["decay"] = {c: ic_decay(panel, c, cfg.horizons) for c in ("REV", "SUR", "MOM", "COMBO")}
    corr_cols = ["REV", "SUR", "MOM", "SIZE", "BM", "VOL"]
    cm = [g[corr_cols].rank().corr().to_numpy() for _, g in panel.groupby("k")]
    numbers["correlations"] = {"cols": corr_cols,
                               "matrix": np.nanmean(np.stack(cm), axis=0).round(3).tolist()}

    # Fama-MacBeth
    log("Fama-MacBeth")
    models = {
        "rev_only": ["REV"],
        "rev_controls": ["REV", *CONTROLS],
        "sur_controls": ["SUR", *CONTROLS],
        "both_controls": ["REV", "SUR", *CONTROLS],
    }
    numbers["fama_macbeth"] = {}
    for name, xs in models.items():
        numbers["fama_macbeth"][name] = fm_summary(fama_macbeth(panel, xs), xs, split)
    xs = models["both_controls"]
    numbers["fama_macbeth"]["both_controls_industry"] = fm_summary(
        fama_macbeth(panel, xs, industry_fe=True), xs, split)
    # Newey-West lag choice: does the conclusion depend on it?
    fm_both = fama_macbeth(panel, xs)
    numbers["nw_lag_sensitivity"] = {
        "lags": list(LAG_GRID),
        "rows": {label: [nw_t(series.to_numpy(), lag) for lag in LAG_GRID] for label, series in (
            ("REV Q5-Q1", sp["REV"]["spread"]), ("SUR Q5-Q1", sp["SUR"]["spread"]),
            (f"{cfg.selected} Q5-Q1", sp[cfg.selected]["spread"]),
            ("FM REV (controls)", fm_both["REV"]), ("FM SUR (controls)", fm_both["SUR"]))}}

    # factors and alphas
    log("factor model")
    fac = factor_returns(panel)
    numbers["factors"] = {c: _period_stats(fac[c], split) for c in fac.columns}
    numbers["alphas"] = {}
    for name in ("REV", "SUR", "COMBO", "MOM"):
        numbers["alphas"][f"{name}_spread"] = alpha_regression(sp[name]["spread"], fac, split)

    # portfolios
    def bt(strategy, costs):
        return run_backtest(strategy, market, cfg.start, end, schedule,
                            BacktestConfig(capital=cfg.capital, costs=costs))

    ports: dict[str, Result] = {}
    for name in ("REV", "MOM", "COMBO", "SUR"):
        log(f"backtest {name} top{cfg.portfolio_n}")
        ports[name] = bt(top_n(funcs[name], cfg.portfolio_n, cfg.min_avg_value, name=name),
                         cfg.costs)
    log("baselines")
    ports["EQUAL"] = bt(equal_weight(cfg.min_avg_value), ZERO_COST)
    ports[BENCHMARK] = bt(buy_and_hold(BENCHMARK), cfg.costs)
    entry_dates = [market.dates[t + 1] for t in ts]
    label_dates = [market.dates[t] for t in ts]
    eq_equal = ports["EQUAL"].equity
    m_equal = monthly_from_equity(eq_equal, entry_dates, label_dates)
    numbers["portfolios"] = {}
    for name, res in ports.items():
        ins, oos = split_curve(res.equity, split)
        e_ins, e_oos = split_curve(eq_equal, split)
        monthly = monthly_from_equity(res.equity, entry_dates, label_dates)
        active_m = monthly - m_equal
        numbers["portfolios"][name] = {
            "full": curve_stats(res.equity), "is": curve_stats(ins), "oos": curve_stats(oos),
            "vs_equal_full": active_stats(res.equity, eq_equal),
            "vs_equal_is": active_stats(ins, e_ins), "vs_equal_oos": active_stats(oos, e_oos),
            "psr_active": probabilistic_sharpe(active_m.to_numpy()),
            "turnover": res.summary()["turnover_per_year"],
            "costs_total": res.summary()["total_costs"],
            "impossible_days": int((res.equity.pct_change().abs() > 0.11).sum()),
            "alpha": alpha_regression(monthly, fac, split) if name != "EQUAL" else None,
        }

    # multiple testing
    trial_sr = {n: numbers["spreads"][n]["sr_monthly"] for n in TRIALS}
    var_sr = float(np.var(list(trial_sr.values()), ddof=1))
    sel = sp[cfg.selected]["spread"].to_numpy()
    numbers["multiple_testing"] = {
        "trials": list(TRIALS), "trial_sr": trial_sr, "var_sr": var_sr,
        "selected": cfg.selected,
        "dsr": {str(n): deflated_sharpe(sel, n, var_sr)
                for n in (len(TRIALS), *cfg.trial_sensitivity)},
        # SUR also counts as one of the trials when it is judged on the full period
        "dsr_sur": {str(n): deflated_sharpe(sp["SUR"]["spread"].to_numpy(), n, var_sr)
                    for n in (len(TRIALS), *cfg.trial_sensitivity)},
        # SUR was pre-registered, so its out-of-sample spread is a single test
        "sur_oos_psr": probabilistic_sharpe(
            sp["SUR"]["spread"][sp["SUR"].index >= split].to_numpy()),
    }

    # event study
    log("event study")
    numbers["event_study"] = event_study(market, market.revenue, cfg.start, end,
                                         cfg.min_avg_value, cfg.event_window, cfg.event_groups)

    # capacity
    log("capacity")
    gross = numbers["portfolios"][cfg.selected]["vs_equal_full"]["active_return"]
    numbers["capacity"] = capacity(ports[cfg.selected], market, cfg.capital, cfg.aum,
                                   cfg.impact_k, gross)
    if "SUR" in ports and cfg.selected != "SUR":
        gross = numbers["portfolios"]["SUR"]["vs_equal_full"]["active_return"]
        numbers["capacity_sur"] = capacity(ports["SUR"], market, cfg.capital, cfg.aum,
                                           cfg.impact_k, gross)
    return DeepResult(cfg, numbers, panel, sp, fac, ports)


def _clean(o):
    """JSON-safe: NaN/inf → None."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def save(res: DeepResult, out_dir: str | Path) -> dict:
    from .deep_report import write_report

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    numbers = _clean(res.numbers)
    (out_dir / "results.json").write_text(json.dumps(numbers, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    write_report(res, numbers, out_dir)
    return numbers
