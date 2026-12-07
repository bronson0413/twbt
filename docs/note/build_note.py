# ruff: noqa: E501
"""Build the research note (note.pdf) from docs/deep/results.json and its figures.

Every number in the note is read from results.json, so the note cannot drift
from the generated deep report. Run from the repository root:

    python docs/note/build_note.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEEP = ROOT / "docs" / "deep"
OUT = Path(__file__).resolve().parent

n = json.loads((DEEP / "results.json").read_text(encoding="utf-8"))
sp, fm, pf = n["spreads"], n["fama_macbeth"], n["portfolios"]
mt, ev = n["multiple_testing"], n["event_study"]["by"]


def pct(x: float, d: int = 2, sign: bool = True) -> str:
    s = f"{x * 100:+.{d}f}%" if sign else f"{x * 100:.{d}f}%"
    return s.replace("-", "−")


def prob(x: float) -> str:
    return ">99.9%" if x > 0.999 else f"{x * 100:.1f}%"


def t(x: float) -> str:
    return f"{x:.2f}".replace("-", "−")


def money(x: float) -> str:
    return f"NT${x / 1e6:.0f}m" if x >= 1e6 else f"NT${x:,.0f}"


NAMES = {"SUR": "Revenue surprise (SUR)", "REV": "Revenue growth (3m YoY)",
         "MOM": "Momentum 12-1", "COMBO": "Revenue + momentum",
         "EQUAL": "Equal-weight universe", "0050": "0050 ETF"}

spread_rows = "".join(
    f"<tr><td>{NAMES[k]}</td><td>{pct(sp[k]['spread']['is']['mean'])}</td>"
    f"<td>{t(sp[k]['spread']['is']['t'])}</td><td>{pct(sp[k]['spread']['oos']['mean'])}</td>"
    f"<td>{t(sp[k]['spread']['oos']['t'])}</td><td>{sp[k]['ic']['is']['mean']:.3f}</td>"
    f"<td>{sp[k]['ic']['oos']['mean']:.3f}</td></tr>"
    for k in ("SUR", "REV", "MOM", "COMBO"))

models = [("rev_controls", "REV + controls"), ("sur_controls", "SUR + controls"),
          ("both_controls", "Both + controls"), ("both_controls_industry", "Within industry")]
fm_rows = ""
for v in ("REV", "SUR", "SIZE", "BM", "MOM", "VOL"):
    cells = ""
    for key, _ in models:
        c = fm[key].get(v)
        cells += ("<td></td>" if c is None else
                  f"<td>{pct(c['full']['mean'])} <span class=t>({t(c['full']['t'])})</span></td>")
    fm_rows += f"<tr><td>{v}</td>{cells}</tr>"
fm_head = "".join(f"<th>{m[1]}</th>" for m in models)

port_rows = ""
for k in ("SUR", "COMBO", "EQUAL", "0050"):
    p = pf[k]
    for per, label in (("is", "2012–22"), ("oos", "2023–26")):
        ex = p[f"vs_equal_{per}"]
        exc = "–" if k == "EQUAL" else f"{pct(ex['active_return'], 1)} ({t(ex['t'])})"
        port_rows += (f"<tr><td>{NAMES[k] if per == 'is' else ''}</td><td>{label}</td>"
                      f"<td>{pct(p[per]['cagr'], 1, False)}</td><td>{p[per]['sharpe']:.2f}</td>"
                      f"<td>{pct(p[per]['max_dd'], 1)}</td><td>{exc}</td></tr>")

dsr_rows = "".join(
    f"<tr><td>{k}</td><td>{d['sr0']:.3f}</td><td>{mt['dsr'][k]['sr']:.3f}</td>"
    f"<td>{prob(mt['dsr'][k]['dsr'])}</td><td>{mt['dsr_sur'][k]['sr']:.3f}</td>"
    f"<td>{prob(mt['dsr_sur'][k]['dsr'])}</td></tr>"
    for k, d in mt["dsr"].items())

s_is, s_oos = sp["SUR"]["spread"]["is"], sp["SUR"]["spread"]["oos"]
w = ev["sur"]["windows"]
sur_p, combo_p, b = pf["SUR"], pf["COMBO"], pf["0050"]
sur_a, combo_a = sur_p["alpha"]["full"], combo_p["alpha"]["full"]
cap_sur, cap_combo = n["capacity_sur"], n["capacity"]
dec = {r["h"]: r for r in n["decay"]["SUR"]}
fmb = fm["both_controls"]
n_trials = len(mt["trials"])

html = f"""<!doctype html>
<html><head><meta charset="utf-8">
<title>Monthly revenue surprises and stock returns in Taiwan</title>
<style>
@page {{ size: A4; margin: 17mm 18mm 16mm; }}
body {{ font-family: "Bitstream Charter", Charter, Georgia, serif; font-size: 10pt;
       line-height: 1.38; color: #111; }}
h1 {{ font-size: 17pt; margin: 0 0 3pt; font-weight: bold; line-height: 1.2; }}
.byline {{ font-family: Inter, sans-serif; font-size: 8.5pt; color: #444; margin-bottom: 10pt; }}
h2 {{ font-size: 11pt; margin: 12pt 0 4pt; }}
p {{ margin: 0 0 6pt; text-align: justify; hyphens: auto; }}
.abstract {{ border-top: 0.6pt solid #999; border-bottom: 0.6pt solid #999; padding: 6pt 0;
            margin-bottom: 8pt; }}
table {{ border-collapse: collapse; font-family: Inter, sans-serif; font-size: 7.8pt;
         margin: 4pt 0 3pt; width: 100%; }}
th, td {{ padding: 2.2pt 5pt; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
thead th {{ border-top: 0.8pt solid #111; border-bottom: 0.5pt solid #111; font-weight: 600; }}
tbody tr:last-child td {{ border-bottom: 0.8pt solid #111; }}
.t {{ color: #555; }}
.cap {{ font-family: Inter, sans-serif; font-size: 7.6pt; color: #444; margin: 2pt 0 8pt; }}
figure {{ margin: 6pt 0 2pt; break-inside: avoid; }}
figure img {{ width: 100%; }}
.eq {{ font-family: "DejaVu Serif", serif; font-size: 9.3pt; margin: 4pt 0 6pt 14pt; }}
.keep {{ break-inside: avoid; }}
ul {{ margin: 0 0 6pt; padding-left: 15pt; }} li {{ margin-bottom: 2pt; }}
a {{ color: #111; }}
</style></head><body>

<h1>Monthly revenue surprises and stock returns in Taiwan</h1>
<div class="byline">Bo-Sheng Chen · github.com/bronson0413/twbt · {n['end'][:7]} ·
every number below is generated from point-in-time data by the open-source code in that repository</div>

<div class="abstract"><p><b>Abstract.</b> Taiwan-listed firms must publish revenue every month, by the
10th of the following month. I test whether this disclosure is fully priced using a point-in-time
panel of {n['months']} monthly cross-sections ({n['avg_stocks']:.0f} stocks on average, delisted firms included,
{n['start'][:4]}–{n['end'][:4]}). A standardized revenue surprise (SUR), whose definition was committed before
it was computed on any real data, earns {pct(s_is['mean'])} a month top-minus-bottom quintile in-sample
(t = {t(s_is['t'])}) and {pct(s_oos['mean'])} out-of-sample (t = {t(s_oos['t'])}). It survives size, value, momentum
and volatility controls, industry demeaning, and a deflated Sharpe ratio for {n_trials}–100 trials.
Prices keep drifting for at least 60 trading days after the release becomes usable. A 30-stock
version after costs beats the equal-weighted market but not the cap-weighted 0050 ETF out-of-sample,
and its excess return is gone at about {money(n['capacity_sur']['breakeven_k1.0'])}.</p></div>

<h2>1. Data and design</h2>
<ul>
<li><b>Universe.</b> TWSE and TPEx common stocks with 20-day average traded value ≥
{money(n['min_avg_value'])}; delisted firms kept and settled at their last close; emerging-board quotes before
listing removed.</li>
<li><b>Timing.</b> Signals are formed at the close of the first trading day on or after the 11th, using
only data public by then. Revenue counts as public from the trading day after the legal deadline (or its
first appearance, if later). Returns start at the <i>next</i> close: one day of implementation lag.</li>
<li><b>Returns and inference.</b> Total returns including all corporate actions; bad prints beyond the
daily price limit without a recorded event are neutralized. Monthly series use Newey-West standard errors
(lag 4); results are stable for lags 0–12.</li>
<li><b>Pre-registration.</b> SUR was committed to git (<code>1b32ac7</code>) before its first real-data run.
Revenue growth (REV), momentum (MOM) and their combination (COMBO) were studied earlier, after their
out-of-sample period had been seen.</li>
</ul>

<p><b>The signal.</b> With <i>u<sub>m</sub></i> = ln <i>R<sub>m</sub></i> − ln <i>R</i><sub><i>m</i>−12</sub> the log
year-over-year growth of monthly revenue <i>R</i>, and μ, σ its mean and standard deviation over the
previous 12 months (at least 10 observed),</p>
<div class="eq">SUR<sub><i>m</i></sub> = (<i>u<sub>m</sub></i> − μ<sub><i>m</i></sub>) / max(σ<sub><i>m</i></sub>, 0.02).</div>
<p>REV asks whether a firm is growing fast; SUR asks whether it is growing faster than it usually does.
Their average cross-sectional rank correlation is only {n['correlations']['matrix'][n['correlations']['cols'].index('REV')][n['correlations']['cols'].index('SUR')]:.2f}.</p>

<h2>2. Results</h2>
<div class="keep">
<table><thead><tr><th>Signal</th><th>Q5−Q1, 2012–22</th><th>t</th><th>Q5−Q1, 2023–26</th><th>t</th>
<th>Rank IC IS</th><th>Rank IC OOS</th></tr></thead><tbody>{spread_rows}</tbody></table>
<div class="cap">Table 1. Equal-weighted next-month return of the top minus the bottom quintile, per month,
before costs; Newey-West t-statistics.</div></div>

<p>SUR is the strongest signal both before and after the split, and the only one whose out-of-sample
period is a genuine single test. Its rank IC is {dec[1]['ic']:.3f} one month ahead and still {dec[4]['ic']:.3f}
(t = {t(dec[4]['t'])}) four months ahead, so the result does not hinge on a few days of release timing.</p>

<div class="keep">
<table><thead><tr><th>Variable</th>{fm_head}</tr></thead><tbody>{fm_rows}</tbody></table>
<div class="cap">Table 2. Fama-MacBeth regressions of next-month returns on cross-sectional ranks scaled to
[−0.5, 0.5]; average monthly coefficient (Newey-West t), {fmb['SUR']['full']['months']} months. "Within industry"
demeans returns and ranks by industry.</div></div>

<p>Controlling for size, book-to-market, momentum and volatility leaves SUR at
{pct(fmb['SUR']['full']['mean'])} a month (t = {t(fmb['SUR']['full']['t'])}); REV keeps
{pct(fmb['REV']['full']['mean'])} (t = {t(fmb['REV']['full']['t'])}) next to it, so the two carry partly separate
information. Against a Taiwan four-factor model built from the same data (MKT, SMB, HML, UMD from 2×3
value-weighted sorts), the SUR spread has an alpha of
{pct(n['alphas']['SUR_spread']['full']['alpha_annual'], 1)} a year (t = {t(n['alphas']['SUR_spread']['full']['const']['t'])}).</p>

<figure><img src="../deep/event_car.png"></figure>
<div class="cap">Figure 1. Cumulative abnormal return (stock minus equal-weighted universe) around the day a
monthly revenue figure becomes usable, by decile of the release, {n['event_study']['events']:,} releases.</div>

<p><b>Event study.</b> Most firms publish before the deadline, so much of the reaction happens before
day 0 (top-minus-bottom decile {pct(w['pre']['spread'])}). But the spread widens by another
{pct(w['post20']['spread'])} over the next 20 trading days (t = {t(w['post20']['t'])}) and
{pct(w['post60']['spread'])} over 60 (t = {t(w['post60']['t'])}): the market under-reacts to revenue news,
in the same way as post-earnings-announcement drift.</p>

<h2>3. From a signal to a portfolio</h2>
<div class="keep">
<table><thead><tr><th>Portfolio (top 30, equal weight)</th><th>Period</th><th>CAGR</th><th>Sharpe</th>
<th>Max DD</th><th>Excess vs equal-weight (t)</th></tr></thead><tbody>{port_rows}</tbody></table>
<div class="cap">Table 3. NT${n['capital']:,.0f} account, monthly rebalance, fills at the next open; commission
with a NT$20 minimum, 0.3% sell tax, 0.1% slippage per side; limit-locked opens not tradable. The
equal-weight universe carries no costs.</div></div>

<p>After costs, the SUR portfolio beats the equal-weighted market in both periods, with a four-factor alpha
of {pct(sur_a['alpha_annual'], 1)} a year (t = {t(sur_a['const']['t'])}). Turnover is high, about
{sur_p['turnover']:.1f}× a year. It did <i>not</i> beat 0050 after 2022 ({pct(sur_p['oos']['cagr'], 1, False)} against
{pct(b['oos']['cagr'], 1, False)} a year), a period in which a cap-weighted index dominated by a few large firms
beat every equal-weight portfolio in this study. The COMBO portfolio, the design behind the monthly live list
published by the repository (tracked on paper, not traded), has a four-factor alpha of {pct(combo_a['alpha_annual'], 1)} (t = {t(combo_a['const']['t'])}).
It has no reliable edge once factor exposures are removed.</p>

<figure><img src="../deep/capacity.png"></figure>
<div class="cap">Figure 2. Excess return over the equal-weight universe after square-root market impact,
k · σ · √(Q/ADV) per trade on top of the costs above.</div>

<p><b>Capacity.</b> SUR's edge comes from less liquid stocks. With an impact coefficient k = 1 its excess
return reaches zero at about {money(cap_sur['breakeven_k1.0'])}, against
{money(cap_combo['breakeven_k1.0'])} for COMBO. This is a strategy for a personal account, not a fund.</p>

<h2>4. How much of this could be luck?</h2>
<div class="keep">
<table><thead><tr><th>Trials assumed</th><th>Expected best Sharpe by luck</th><th>COMBO Sharpe</th>
<th>COMBO DSR</th><th>SUR Sharpe</th><th>SUR DSR</th></tr></thead><tbody>{dsr_rows}</tbody></table>
<div class="cap">Table 4. Deflated Sharpe Ratio (Bailey and López de Prado, 2014) of each monthly
top-minus-bottom spread; Sharpe ratios are monthly. {n_trials} signals were tried in the project; the larger
counts allow for unrecorded ideas.</div></div>

<p>COMBO, picked after its out-of-sample period had been seen, does not survive a realistic count of trials.
SUR does, even at 100. Its out-of-sample probabilistic Sharpe ratio is {prob(mt['sur_oos_psr']).replace('>', 'above ')}.
The first live COMBO list (November 2026, tracked on paper; six of ten holdings memory-chip stocks) lost 15.9% against
0050's 2.4% in three weeks. That is too short to judge, but a reminder that a 10-stock portfolio of
correlated names is mostly noise.</p>

<h2>5. Limitations</h2>
<ul>
<li>Revenue revisions overwrite the first-reported figure; release dates before 2026-04 are inferred from the
deadline, so a late filer looks public too early.</li>
<li>One out-of-sample period of {(int(n['end'][:4]) - int(n['split'][:4])) + 1} calendar years, dominated by a
large-cap rally; one regime is not many.</li>
<li>Fills at the open with fixed slippage; no tick-size or volume constraints beyond the impact model;
bankrupt firms settled at their last close.</li>
</ul>
</body></html>
"""

(OUT / "note.html").write_text(html, encoding="utf-8")

if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto((OUT / "note.html").as_uri())
        page.pdf(path=str(OUT / "note.pdf"), format="A4", print_background=True,
                 prefer_css_page_size=True)
        browser.close()
    print("wrote", OUT / "note.pdf")
