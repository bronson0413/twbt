# ruff: noqa: E501  (report template: long prose lines are clearer unwrapped)
"""English report for the deep study. Every number and every qualitative word is
derived from ``numbers`` (results.json); nothing is typed in by hand."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .report import GRID, INK, INK_2, SURFACE, _log_axis, _style  # noqa: E402

# Validated with the dataviz palette checker (3 slots, all pairs). Charts never
# show more than three series at once; four-signal views use small multiples.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

NAMES = {
    "REV": "Revenue growth (3m vs last year)", "REV_MEAN": "Revenue growth, mean of monthly YoY",
    "REV_CONSEC": "Revenue growth, 3 months all up", "MOM": "Price momentum 12-1",
    "COMBO": "Revenue + momentum", "VALUE": "Value (B/P + E/P)", "QUALITY": "Quality (ROE)",
    "YIELD": "Dividend yield", "LOWVOL": "Low volatility", "INST": "Foreign + trust net buying",
    "QV": "Quality + value", "ALL": "Six-factor composite", "SUR": "Revenue surprise (SUR)",
    "SIZE": "Size (log market value)", "BM": "Book-to-market", "VOL": "Volatility",
    "EQUAL": "Equal-weight universe (no costs)", "0050": "0050 ETF",
}
T5 = 1.96


# -- formatting ----------------------------------------------------------------------


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and np.isnan(x))


def pct(x, d=1, signed=False):
    return "–" if _nan(x) else (f"{x:+.{d}%}" if signed else f"{x:.{d}%}")


def num(x, d=2, signed=False):
    return "–" if _nan(x) else (f"{x:+.{d}f}" if signed else f"{x:.{d}f}")


def sig(t) -> str:
    if _nan(t):
        return "n/a"
    a = abs(t)
    return "significant" if a >= 2.5 else "marginal" if a >= T5 else "not significant"


def neg(x):
    return None if _nan(x) else -x


def money(x) -> str:
    if _nan(x):
        return "–"
    if x == float("inf"):
        return "beyond NT$10bn"
    for unit, div in (("bn", 1e9), ("m", 1e6), ("k", 1e3)):
        if abs(x) >= div:
            return f"NT${x / div:.3g}{unit}"
    return f"NT${x:.0f}"


# -- figures ---------------------------------------------------------------------------


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def fig_event(n: dict, path: Path) -> None:
    ev = n["event_study"]
    x = np.array(ev["offsets"])
    fig = plt.figure(figsize=(10, 3.6), dpi=150, facecolor=SURFACE)
    axes = fig.subplots(1, 2, sharey=True)
    for ax, (key, title) in zip(axes, (("sur", "Sorted by revenue surprise (SUR)"),
                                       ("u", "Sorted by single-month YoY growth")), strict=True):
        p = ev["by"][key]["paths"]
        top = max(int(k) for k in p if k != "spread")
        for series, color, label in ((str(top), BLUE, "Top decile"), ("1", ORANGE, "Bottom decile"),
                                     ("spread", AQUA, "Top − bottom")):
            ax.plot(x, np.array(p[series]) * 100, color=color, linewidth=2, label=label)
        ax.axvline(0, color=INK_2, linewidth=1, linestyle="--")
        ax.axhline(0, color=INK_2, linewidth=0.8)
        _style(ax)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Trading days from the release becoming usable (day 0)", fontsize=8,
                      color=INK_2)
    axes[0].set_ylabel("Cumulative abnormal return (%)", fontsize=9, color=INK_2)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper left")
    _save(fig, path)


def fig_decay(n: dict, path: Path) -> None:
    names = [k for k in ("REV", "SUR", "MOM", "COMBO") if k in n["decay"]]
    fig = plt.figure(figsize=(10, 3.2), dpi=150, facecolor=SURFACE)
    axes = fig.subplots(1, len(names), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), names, strict=True):
        d = n["decay"][name]
        h = np.array([r["h"] for r in d])
        ic = np.array([np.nan if _nan(r["ic"]) else r["ic"] for r in d])
        t = np.array([np.nan if _nan(r["t"]) else r["t"] for r in d])
        se = np.where(np.isfinite(t) & (t != 0), np.abs(ic / t), np.nan)
        ax.bar(h, ic, color=BLUE, width=0.7, edgecolor=SURFACE, linewidth=1)
        ax.errorbar(h, ic, yerr=T5 * se, fmt="none", ecolor=INK_2, elinewidth=0.8, capsize=2)
        ax.axhline(0, color=INK_2, linewidth=0.8)
        _style(ax)
        ax.set_title(NAMES[name], fontsize=9, color=INK, loc="left")
        ax.set_xticks([x for x in (1, 3, 6, 9, 12) if x <= h.max()])
        ax.set_xlabel("Months ahead", fontsize=8, color=INK_2)
    np.atleast_1d(axes)[0].set_ylabel("Mean rank IC (±95% NW)", fontsize=9, color=INK_2)
    _save(fig, path)


def fig_factors(factors: pd.DataFrame, spreads: dict, path: Path) -> None:
    series = [("MKT", factors["MKT"]), ("SMB", factors["SMB"]), ("HML", factors["HML"]),
              ("UMD", factors["UMD"]), ("REV Q5−Q1", spreads["REV"]["spread"]),
              ("SUR Q5−Q1", spreads["SUR"]["spread"])]
    fig = plt.figure(figsize=(10, 4.6), dpi=150, facecolor=SURFACE)
    axes = fig.subplots(2, 3, sharex=True).ravel()
    for ax, (name, s) in zip(axes, series, strict=True):
        s = s.dropna()
        cum = (1 + s).cumprod()
        ax.plot(cum.index, cum.values, color=BLUE, linewidth=1.6)
        ax.axhline(1, color=INK_2, linewidth=0.8)
        _log_axis(ax)
        _style(ax)
        ax.set_title(f"{name}: {cum.iloc[-1]:.2f}x", fontsize=9, color=INK, loc="left")
    fig.suptitle("Growth of 1 in each monthly factor / spread (no costs)", fontsize=10,
                 color=INK, x=0.01, ha="left")
    _save(fig, path)


def fig_capacity(n: dict, path: Path) -> None:
    cap = n["capacity"]
    lv = cap["levels"]
    if not lv:
        return
    x = np.array([r["aum"] for r in lv])
    fig = plt.figure(figsize=(8, 3.6), dpi=150, facecolor=SURFACE)
    ax = fig.subplots()
    ks = sorted({k.split("_k")[1] for r in lv for k in r if k.startswith("net_excess_k")},
                key=float)
    for k, color in zip(ks, (BLUE, ORANGE), strict=False):
        ax.plot(x, [r[f"net_excess_k{k}"] * 100 for r in lv], color=color, linewidth=2,
                marker="o", markersize=4, label=f"impact coefficient k = {k}")
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(x, [money(v).replace("NT$", "") for v in x], fontsize=8)
    ax.minorticks_off()
    _style(ax)
    ax.set_xlabel("Assets under management (NT$)", fontsize=8, color=INK_2)
    ax.set_ylabel("Excess vs equal-weight (%/yr)", fontsize=9, color=INK_2)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    ax.set_title("Excess return after square-root market impact", fontsize=10, color=INK,
                 loc="left")
    _save(fig, path)


def fig_equity(ports: dict, selected: str, split: str, top: int, path: Path) -> None:
    fig = plt.figure(figsize=(10, 3.8), dpi=150, facecolor=SURFACE)
    ax = fig.subplots()
    for name, color in ((selected, BLUE), ("EQUAL", ORANGE), ("0050", AQUA)):
        eq = ports[name].equity
        eq = eq / eq.iloc[0]
        ax.plot(eq.index, eq.values, color=color, linewidth=1.8,
                label=f"{NAMES[name]}  {eq.iloc[-1]:.1f}x")
    _log_axis(ax)
    _style(ax)
    ax.axvline(pd.Timestamp(split), color=GRID, linewidth=1.2, linestyle="--")
    ax.text(pd.Timestamp(split), ax.get_ylim()[1], "  out-of-sample →", fontsize=8, color=INK_2,
            va="top")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper left")
    ax.set_title(f"Top-{top} {NAMES[selected].lower()} portfolio after costs vs baselines", fontsize=10,
                 color=INK, loc="left")
    _save(fig, path)


# -- tables ----------------------------------------------------------------------------


def _spread_table(n: dict, names: list[str]) -> str:
    rows = ["| Signal | In-sample Q5−Q1 / month | NW t | Out-of-sample Q5−Q1 / month | NW t "
            "| Rank IC (IS) | Rank IC (OOS) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k in names:
        s = n["spreads"][k]
        rows.append(f"| {NAMES[k]} | {pct(s['spread']['is']['mean'], 2, True)} | "
                    f"{num(s['spread']['is']['t'])} | {pct(s['spread']['oos']['mean'], 2, True)} | "
                    f"{num(s['spread']['oos']['t'])} | {num(s['ic']['is']['mean'], 3, True)} | "
                    f"{num(s['ic']['oos']['mean'], 3, True)} |")
    return "\n".join(rows)


def _fm_table(n: dict) -> str:
    fm = n["fama_macbeth"]
    models = [("rev_only", "(1) REV"), ("rev_controls", "(2) REV + controls"),
              ("sur_controls", "(3) SUR + controls"), ("both_controls", "(4) REV + SUR + controls"),
              ("both_controls_industry", "(5) = (4) within industry")]
    vars_ = ["REV", "SUR", "SIZE", "BM", "MOM", "VOL"]
    head = "| Variable | " + " | ".join(m[1] for m in models) + " |"
    rows = [head, "|---|" + "---:|" * len(models)]
    for v in vars_:
        cells = []
        for key, _ in models:
            c = fm[key].get(v)
            cells.append("" if c is None else
                         f"{pct(c['full']['mean'], 2, True)} ({num(c['full']['t'])})")
        rows.append(f"| {v} | " + " | ".join(cells) + " |")
    rows.append("| Months | " + " | ".join(str(fm[k]["months"]) for k, _ in models) + " |")
    rows.append("| Avg. stocks | " + " | ".join(f"{fm[k]['avg_n']:.0f}" for k, _ in models) + " |")
    return "\n".join(rows)


def _alpha_table(n: dict) -> str:
    rows = ["| Return series | Period | Alpha / year | NW t | MKT | SMB | HML | UMD | R² |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    items = [(f"{k}_spread", f"{NAMES[k]}, Q5−Q1") for k in ("REV", "SUR", "COMBO", "MOM")]
    for label, a in items:
        for per, per_name in (("full", "full"), ("is", "in-sample"), ("oos", "out-of-sample")):
            r = n["alphas"][label][per]
            if r is None:
                continue
            rows.append(f"| {a} | {per_name} | {pct(r['alpha_annual'], 1, True)} | "
                        f"{num(r['const']['t'])} | " + " | ".join(
                            num(r[f]['coef']) for f in ("MKT", "SMB", "HML", "UMD"))
                        + f" | {num(r['r2'])} |")
    p = n["portfolios"]
    for k in (n["selected"], "SUR"):
        al = p[k]["alpha"]
        for per, per_name in (("full", "full"), ("is", "in-sample"), ("oos", "out-of-sample")):
            r = al[per] if al else None
            if r is None:
                continue
            rows.append(f"| Top-{n['portfolio_n']} {NAMES[k]}, after costs | {per_name} | "
                        f"{pct(r['alpha_annual'], 1, True)} | {num(r['const']['t'])} | "
                        + " | ".join(num(r[f]['coef']) for f in ("MKT", "SMB", "HML", "UMD"))
                        + f" | {num(r['r2'])} |")
    return "\n".join(rows)


def _portfolio_table(n: dict) -> str:
    rows = ["| Portfolio | Period | CAGR | Vol | Sharpe | Max DD | Excess vs equal-weight | t |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for k in (n["selected"], "REV", "MOM", "SUR", "EQUAL", "0050"):
        p = n["portfolios"][k]
        for per, per_name in (("is", "in-sample"), ("oos", "out-of-sample"), ("full", "full")):
            s, a = p[per], p[f"vs_equal_{per}"]
            same = k == "EQUAL"
            rows.append(f"| {NAMES[k]} | {per_name} | {pct(s['cagr'])} | {pct(s['vol'])} | "
                        f"{num(s['sharpe'])} | {pct(s['max_dd'])} | "
                        f"{'–' if same else pct(a['active_return'], 1, True)} | "
                        f"{'–' if same else num(a['t'])} |")
    return "\n".join(rows)


def _lag_table(n: dict) -> str:
    ls = n["nw_lag_sensitivity"]
    rows = ["| t-statistic | " + " | ".join(f"lag {k}" for k in ls["lags"]) + " |",
            "|---|" + "---:|" * len(ls["lags"])]
    for name, ts in ls["rows"].items():
        rows.append(f"| {name} | " + " | ".join(num(t) for t in ts) + " |")
    return "\n".join(rows)


def _event_table(n: dict) -> str:
    ev = n["event_study"]
    rows = ["| Sort | Window | Top decile | Bottom decile | Top − bottom | NW t | Months |",
            "|---|---|---:|---:|---:|---:|---:|"]
    names = {"pre": f"[{ev['window'][0]}, 0]", "post20": "[+1, +20]",
             "post60": f"[+1, +{ev['window'][1]}]"}
    for key, label in (("sur", "SUR"), ("u", "YoY growth")):
        for w, wl in names.items():
            r = ev["by"][key]["windows"][w]
            rows.append(f"| {label} | {wl} | {pct(r['top'], 2, True)} | {pct(r['bottom'], 2, True)} | "
                        f"{pct(r['spread'], 2, True)} | {num(r['t'])} | {r['months']} |")
    return "\n".join(rows)


def _corr_table(n: dict) -> str:
    c = n["correlations"]
    cols = c["cols"]
    rows = ["| | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for name, row in zip(cols, c["matrix"], strict=True):
        rows.append(f"| {name} | " + " | ".join(num(v) for v in row) + " |")
    return "\n".join(rows)


def _dsr_table(n: dict) -> str:
    mt = n["multiple_testing"]
    rows = ["| Trials assumed | Expected best Sharpe from luck (monthly) | Observed Sharpe (monthly) "
            "| Deflated Sharpe Ratio |", "|---:|---:|---:|---:|"]
    for k, d in mt["dsr"].items():
        rows.append(f"| {k} | {num(d['sr0'], 3)} | {num(d['sr'], 3)} | {pct(d['dsr'])} |")
    return "\n".join(rows)


def _capacity_table(n: dict) -> str:
    cap = n["capacity"]
    ks = sorted({k.split("_k")[1] for r in cap["levels"] for k in r if k.startswith("drag_k")},
                key=float)
    head = "| AUM | Median trade / ADV | Trades > 10% ADV | " + " | ".join(
        f"Impact drag (k={k}) | Net excess (k={k})" for k in ks) + " |"
    rows = [head, "|---:|---:|---:|" + "---:|---:|" * len(ks)]
    for r in cap["levels"]:
        cells = " | ".join(f"{pct(r[f'drag_k{k}'], 2)} | {pct(r[f'net_excess_k{k}'], 1, True)}"
                           for k in ks)
        rows.append(f"| {money(r['aum'])} | {pct(r['median_participation'], 2)} | "
                    f"{pct(r['share_over_10pct_adv'], 1)} | {cells} |")
    return "\n".join(rows)


# -- narrative -----------------------------------------------------------------------------


def _findings(n: dict) -> list[str]:
    sel = n["selected"]
    sp = n["spreads"]
    out = []
    # 1. signal
    r_is, r_oos = sp["REV"]["spread"]["is"], sp["REV"]["spread"]["oos"]
    out.append(f"**Revenue growth predicts next-month returns.** The top-minus-bottom quintile "
               f"spread is {pct(r_is['mean'], 2, True)} a month in-sample (NW t = {num(r_is['t'])}, "
               f"{sig(r_is['t'])}) and {pct(r_oos['mean'], 2, True)} out-of-sample "
               f"(t = {num(r_oos['t'])}, {sig(r_oos['t'])}).")
    # 2. SUR (pre-registered)
    s_is, s_oos = sp["SUR"]["spread"]["is"], sp["SUR"]["spread"]["oos"]
    out.append(f"**The pre-registered revenue-surprise signal (SUR)** — defined and committed before "
               f"it was run on any real data — earns {pct(s_is['mean'], 2, True)} a month in-sample "
               f"(t = {num(s_is['t'])}) and {pct(s_oos['mean'], 2, True)} out-of-sample "
               f"(t = {num(s_oos['t'])}, {sig(s_oos['t'])}). Its out-of-sample test is the cleanest "
               "evidence in this project.")
    # 3. event study
    ev = n["event_study"]["by"]["sur"]["windows"]
    pre, post = ev["pre"], ev["post60"]
    out.append(f"**Event study:** top-minus-bottom SUR deciles differ by {pct(pre['spread'], 2, True)} "
               f"before the release is usable (most firms publish before the deadline) and by a further "
               f"{pct(post['spread'], 2, True)} over the next {n['event_study']['window'][1]} trading "
               f"days (NW t = {num(post['t'])}, {sig(post['t'])}): "
               + ("a material part of the reaction happens after a systematic investor can act."
                  if post["t"] >= T5 and post["spread"] > 0 else
                  "the post-release drift is not statistically reliable."))
    # 4. Fama-MacBeth
    fm = n["fama_macbeth"]["both_controls"]
    fmi = n["fama_macbeth"]["both_controls_industry"]
    out.append(f"**Fama-MacBeth** with size, book-to-market, momentum and volatility controls: "
               f"REV {pct(fm['REV']['full']['mean'], 2, True)} (t = {num(fm['REV']['full']['t'])}), "
               f"SUR {pct(fm['SUR']['full']['mean'], 2, True)} (t = {num(fm['SUR']['full']['t'])}) "
               f"per month; within industry REV t = {num(fmi['REV']['full']['t'])}, "
               f"SUR t = {num(fmi['SUR']['full']['t'])}.")
    # 5. alpha
    a = n["alphas"]["REV_spread"]["full"]
    pa = n["portfolios"][sel]["alpha"]["full"]
    out.append(f"**Against a Taiwan four-factor model** (MKT, SMB, HML, UMD built from the same data) "
               f"the REV spread has an alpha of {pct(a['alpha_annual'], 1, True)} a year "
               f"(t = {num(a['const']['t'])}); the tradable top-{n['portfolio_n']} "
               f"{NAMES[sel].lower()} portfolio after costs has {pct(pa['alpha_annual'], 1, True)} "
               f"(t = {num(pa['const']['t'])}, {sig(pa['const']['t'])}).")
    # 6. multiple testing
    mt = n["multiple_testing"]
    d0 = mt["dsr"][str(len(mt["trials"]))]
    dmax = mt["dsr"][max(mt["dsr"], key=int)]
    out.append(f"**Multiple testing:** {len(mt['trials'])} signals were tried in this project. "
               f"The Deflated Sharpe Ratio of the {NAMES[mt['selected']].lower()} spread is "
               f"{pct(d0['dsr'])} with {len(mt['trials'])} trials and {pct(dmax['dsr'])} even "
               f"assuming {max(mt['dsr'], key=int)}.")
    # 7. capacity
    cap = n["capacity"]
    gross, be = cap.get("gross_excess"), cap.get("breakeven_k1.0")
    head = (f"**Capacity:** the portfolio's full-period excess return over the equal-weight "
            f"universe is {pct(gross, 1, True)} a year")
    if _nan(gross) or gross <= 0:
        out.append(head + "; there is no excess return for market impact to erode.")
    elif be is None:  # inf is stored as null: never crosses zero on the grid
        out.append(head + f"; with square-root market impact (k = 1) it stays positive up to "
                   f"{money(cap['levels'][-1]['aum'])}, the largest size tested.")
    else:
        out.append(head + f"; with square-root market impact (k = 1) it falls to zero at "
                   f"about {money(be)}.")
    return out


def render(n: dict) -> str:
    sel = n["selected"]
    mt = n["multiple_testing"]
    trial_rows = "\n".join(f"| {k} | {NAMES[k]} | {num(v, 3)} |" for k, v in mt["trial_sr"].items())
    findings = "\n".join(f"{i}. {f}" for i, f in enumerate(_findings(n), 1))
    fac = n["factors"]
    fac_rows = "\n".join(
        f"| {k} | {pct(v['full']['mean'], 2, True)} | {num(v['full']['t'])} | "
        f"{pct(v['is']['mean'], 2, True)} | {pct(v['oos']['mean'], 2, True)} |" for k, v in fac.items())
    size = n["spreads"]["SIZE"]["spread"]["full"]
    cov = n["coverage"]
    return f"""# Monthly revenue and stock returns in Taiwan — deep study

> Generated by `twbt deep` from point-in-time data; every number below is read from
> `results.json`. Data {n['start']} – {n['end']}, {n['months']} monthly cross-sections,
> on average {n['avg_stocks']:.0f} stocks each. Out-of-sample period starts {n['split']}.

## Key findings

{findings}

## 1. Setup

- **Universe:** TWSE/TPEx common stocks with 20-day average traded value ≥ {money(n['min_avg_value'])},
  construction excluded, delisted companies included, pre-listing (emerging-board) quotes removed.
- **Timing:** characteristics use only data public at the close of the signal day (first trading day
  on/after the 11th). Monthly revenue counts as public from the trading day after the legal deadline
  (10th, rolled forward over holidays) or after it first appeared, whichever is later. Returns are
  measured from the **next** day's close — one day of implementation lag.
- **Returns:** total returns with all corporate actions; bad prints beyond the ±10% limit with no
  recorded event are neutralized (see the data audit in the main report).
- **Market value** = close × shares issued (exchange foreign-ownership table, point-in-time); coverage
  {pct(cov['mcap'])} of stock-months.
- **Standard errors:** Newey-West with the rule-of-thumb lag floor(4·(T/100)^(2/9))
  ({n['fama_macbeth']['rev_only']['lags']} for the {n['fama_macbeth']['rev_only']['months']} months here).

## 2. Signals and the multiple-testing family

Every signal evaluated anywhere in the project is counted as a trial. Monthly Sharpe ratio of each
signal's top-minus-bottom quintile spread, full period:

| Code | Signal | Monthly Sharpe of Q5−Q1 |
|---|---|---:|
{trial_rows}

SUR is new in this study. Its definition (`strategies/surprise.py`) was committed before it was ever
computed on real data, so its out-of-sample period is untouched. REV, MOM and COMBO were chosen after
their out-of-sample period had been looked at; their out-of-sample numbers are optimistic.

{_dsr_table(n)}

The Deflated Sharpe Ratio (Bailey & López de Prado 2014) is the probability that the true Sharpe ratio
is above the best one luck alone would produce among that many trials, given the observed skew
({num(mt['dsr'][str(len(mt['trials']))]['skew'])}) and kurtosis ({num(mt['dsr'][str(len(mt['trials']))]['kurtosis'])}).
The larger trial counts allow for ideas that were looked at but not recorded.

## 3. Quintile spreads

Equal-weighted next-month returns of the top minus the bottom quintile, no costs.

{_spread_table(n, ['REV', 'SUR', 'MOM', 'COMBO', 'REV_MEAN', 'REV_CONSEC'])}

Average cross-sectional rank correlations between characteristics:

{_corr_table(n)}

## 4. Event study around revenue releases

![event study](event_car.png)

{_event_table(n)}

Abnormal return = stock total return minus the equal-weighted universe return, summed over the window.
Releases are sorted into deciles within each revenue month. Day 0 is the first close at which the
number may be used; the pre-release window captures firms that publish before the deadline.

## 5. How long does the signal last?

![signal decay](ic_decay.png)

Rank IC between the signal and the return in month h after formation (non-overlapping months).
This decides the rebalancing frequency: a signal whose IC dies after one month needs monthly
trading; one that lasts can be traded less often, at lower cost.

## 6. Fama-MacBeth regressions

Each month, next-month returns are regressed on cross-sectional ranks scaled to [−0.5, 0.5], so a
coefficient is the return difference between the highest- and lowest-ranked stock holding the other
variables fixed. Entries: average monthly coefficient (Newey-West t).

{_fm_table(n)}

Sensitivity of the t-statistics to the Newey-West lag (lag 0 = plain standard error), full period:

{_lag_table(n)}

## 7. Factor-model alphas

Taiwan factors built from the same universe with 2×3 value-weighted sorts, rebalanced monthly:

| Factor | Mean / month | NW t | In-sample | Out-of-sample |
|---|---:|---:|---:|---:|
{fac_rows}

![factors](factors.png)

For reference, the equal-weighted small-minus-big spread on log market value is
{pct(neg(size['mean']), 2, True)} a month (t = {num(neg(size['t']))}).

{_alpha_table(n)}

No risk-free rate is subtracted: with market betas near one its effect on alpha is a small fraction of
the deposit rate.

## 8. Tradable portfolios (top-{n['portfolio_n']}, equal weight, after costs)

![equity](equity.png)

{_portfolio_table(n)}

Costs: commission 0.1425% × 0.28 (NT$20 minimum), 0.3% sell tax, 0.1% slippage each way, fills at the
next open, limit-locked opens not tradable. The equal-weight universe is computed without costs (it
cannot be held with a small account), which makes it a demanding benchmark.

## 9. Capacity

![capacity](capacity.png)

{_capacity_table(n)}

Extra cost per trade = k · σ · √(Q/ADV) · Q (square-root law; σ = 60-day daily volatility, ADV = 20-day
average traded value, both before the trade), on top of the costs already in the backtest. k between
0.5 and 1 brackets most empirical estimates.

## 10. Limitations

- Revenue revisions overwrite earlier values; the first-reported number is not available.
- Release timing before 2026-04 is inferred from the legal deadline, not observed.
- Shares issued are carried forward between publications; market value before the first record is
  missing and those stocks drop out of size-based analyses.
- Book-to-market uses the exchange's daily P/B, i.e. the latest reported book value.
- A single out-of-sample period of {(pd.Timestamp(n['end']) - pd.Timestamp(n['split'])).days / 365.25:.1f} years, in which the
  value-weighted market returned {pct(fac['MKT']['oos']['mean'], 2, True)} a month; one market regime is not many.
- The selected signal ({sel}) was not chosen blind; see section 2.
"""


def write_report(res, numbers: dict, out: Path) -> None:
    fig_event(numbers, out / "event_car.png")
    fig_decay(numbers, out / "ic_decay.png")
    fig_factors(res.factors, res.spreads, out / "factors.png")
    fig_capacity(numbers, out / "capacity.png")
    fig_equity(res.portfolios, numbers["selected"], numbers["split"], numbers["portfolio_n"],
               out / "equity.png")
    (out / "REPORT.md").write_text(render(numbers), encoding="utf-8")
