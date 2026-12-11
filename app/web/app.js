"use strict";
// 台股日報: market.json (public TWSE data, rebuilt after each close) + holdings kept
// only in this browser's localStorage. Nothing about the holdings is sent anywhere.

const KEY = "twapp.v1";
const DEFAULTS = {
  holdings: [],                       // {code, shares, cost, group}
  targets: {},                        // group -> target %
  drift: 5, drop: 3, exdivDays: 14, discount: 0.65,
  relay: "",                          // own Cloudflare Worker for live quotes (app/worker.js)
};
// The owner's Worker, used when the settings field is left empty; a fork sets its own here.
const DEFAULT_RELAY = "https://twbt-quote.cdd72981.workers.dev";
const relayUrl = () => (state.relay || DEFAULT_RELAY || "").replace(/\/+$/, "");
const $ = (s) => document.querySelector(s);
let state = load();
let M = null;                          // market.json
let Q = null;                          // quotes.json (intraday, only while it is newer than M)

// ---------- storage ----------
function load() {
  try {
    const s = JSON.parse(localStorage.getItem(KEY) || "null");
    return s ? { ...DEFAULTS, ...s } : { ...DEFAULTS };
  } catch { return { ...DEFAULTS }; }
}
function save() {
  try { localStorage.setItem(KEY, JSON.stringify(state)); } catch { /* private mode */ }
}

// ---------- formatting ----------
const nf0 = new Intl.NumberFormat("zh-TW", { maximumFractionDigits: 0 });
const nf2 = new Intl.NumberFormat("zh-TW", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const money = (x) => (x < 0 ? "−" : "") + nf0.format(Math.abs(Math.round(x)));
const signed = (x) => (x > 0 ? "+" : x < 0 ? "−" : "") + nf0.format(Math.abs(Math.round(x)));
const pct = (x, d = 2) => x == null || !isFinite(x) ? "–"
  : (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x * 100).toFixed(d) + "%";
const cls = (x) => (x > 0 ? "up" : x < 0 ? "down" : "flat");   // Taiwan: red up, green down
const px = (x) => x == null ? "–" : x >= 100 ? nf2.format(x).replace(/\.00$/, ".0") : nf2.format(x);
const md = (iso) => { const [, m, d] = iso.split("-"); return `${+m}/${+d}`; };
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;",
  '"': "&quot;", "'": "&#39;" }[c]));

// ---------- series helpers ----------
function lastTwo(arr) {             // last close and the close before it (skipping gaps)
  let i = arr.length - 1;
  while (i >= 0 && arr[i] == null) i--;
  let j = i - 1;
  while (j >= 0 && arr[j] == null) j--;
  return { last: i >= 0 ? arr[i] : null, prev: j >= 0 ? arr[j] : null, fresh: i === arr.length - 1 };
}
function ma(arr, n) {
  const v = arr.filter((x) => x != null).slice(-n);
  return v.length < n ? null : v.reduce((a, b) => a + b, 0) / n;
}
function maxOf(arr, n) { const v = arr.filter((x) => x != null).slice(-n); return v.length ? Math.max(...v) : null; }

// ---------- computations ----------
function positions() {
  const rows = state.holdings.filter((h) => h.code && +h.shares > 0).map((h) => {
    const series = M.closes[h.code] || [];
    let { last, prev, fresh } = lastTwo(series);
    const iq = Q && Q.q[h.code];
    if (iq) { [last, prev] = iq; fresh = true; }        // intraday: last trade vs yesterday's close
    const shares = +h.shares, cost = +h.cost || 0;
    const mv = last != null ? shares * last : 0;
    return {
      ...h, shares, cost, name: M.names[h.code] || h.code, series, last, prev, fresh,
      chg: last != null && prev ? last / prev - 1 : null,
      dayPL: last != null && prev != null ? shares * (last - prev) : 0,
      mv, upl: last != null && cost ? shares * (last - cost) : null,
      uplPct: last != null && cost ? last / cost - 1 : null,
      ma60: ma(series, 60), high120: maxOf(series, 120),
    };
  });
  const total = rows.reduce((a, r) => a + r.mv, 0);
  rows.forEach((r) => { r.w = total ? r.mv / total : 0; });
  return { rows, total };
}

function groups(rows, total) {
  const g = {};
  for (const r of rows) {
    const k = r.group || "未分類";
    g[k] = g[k] || { name: k, mv: 0, rows: [] };
    g[k].mv += r.mv; g[k].rows.push(r);
  }
  for (const k in g) {
    g[k].w = total ? g[k].mv / total : 0;
    const t = state.targets[k];
    g[k].target = t === "" || t == null || isNaN(+t) ? null : +t / 100;
  }
  return Object.values(g).sort((a, b) => b.mv - a.mv);
}

function marketView() {
  const idx = M.index, n = idx.length;
  let last = idx[n - 1], prev = idx[n - 2];
  if (Q && Q.index) [last, prev] = Q.index;
  const fl = M.flows || [];
  let streak = 0;
  for (let i = fl.length - 1; i >= 0; i--) {
    const s = Math.sign(fl[i].foreign);
    if (!s) break;
    if (!streak || Math.sign(streak) === s) streak += s; else break;
  }
  return {
    date: M.index_dates[n - 1], last, chg: prev ? last / prev - 1 : null,
    ma20: ma(idx, 20), ma60: ma(idx, 60), high120: maxOf(idx, 120),
    flow: fl.length && fl[fl.length - 1].date === M.index_dates[n - 1] ? fl[fl.length - 1] : null,
    streak,
  };
}

function actions(P, G, mk) {
  const out = [];
  const today = mk.date;
  const horizon = new Date(Date.parse(today) + state.exdivDays * 864e5).toISOString().slice(0, 10);
  for (const r of P.rows) {
    for (const e of (M.exdiv || []).filter((e) => e.code === r.code && e.date <= horizon)) {
      const cash = e.cash ? `，每股現金 ${e.cash} 元，預估入帳約 NT$${money(e.cash * r.shares)}` : "";
      const kind = { "息": "除息", "權": "除權", "權息": "除權息" }[e.kind] || e.kind || "除權息";
      out.push({ tag: "除息", text: `${r.name} ${md(e.date)} ${kind}${cash}。除息前一天買進才領得到；` +
        "單筆股利 2 萬元以上會扣 2.11% 二代健保補充保費。" });
    }
  }
  const fell = P.rows.filter((r) => r.chg != null && r.chg <= -state.drop / 100)
    .sort((a, b) => a.chg - b.chg);
  if (fell.length) {
    const loss = fell.reduce((a, r) => a + r.dayPL, 0);
    out.push({ tag: "大跌", warn: true, text: `${Q ? "盤中" : "今天"}跌超過 ${state.drop}%：` +
      fell.map((r) => `${r.name} ${pct(r.chg)}`).join("、") + `，這幾檔合計少了 NT$${money(-loss)}。` +
      "長期持有或定期定額的話照原本計畫就好；如果這個跌幅讓你睡不好，代表部位可能太大。" });
  }
  for (const g of G) {
    if (g.target == null) continue;
    const d = g.w - g.target;
    if (Math.abs(d) * 100 >= state.drift) {
      const need = Math.abs(d) * P.total;
      out.push({ tag: "比例", warn: true, text: `${g.name} 佔 ${pct(g.w, 1).replace("+", "")}，目標 ${(g.target * 100).toFixed(0)}%，` +
        (d > 0 ? `偏高約 NT$${money(need)}。可以考慮下次加碼先買其他類別，不一定要賣。`
               : `偏低約 NT$${money(need)}。可以考慮下次加碼優先買這一類（用下方「加碼分配」）。`) });
    }
  }
  if (mk.ma60 && mk.last < mk.ma60) {
    out.push({ tag: "大盤", text: `加權指數 ${nf0.format(mk.last)} 在 60 日均線（${nf0.format(mk.ma60)}）之下，` +
      `距離近 120 日高點 ${pct(mk.last / mk.high120 - 1, 1)}。這是描述現況，不是預測。` });
  }
  if (!out.length) out.push({ tag: "OK", text: "今天沒有需要操作的事。" });
  return out;
}

function contribution(amount, P, G) {
  const total = P.total + amount;
  const withT = G.filter((g) => g.target != null);
  if (!withT.length) return { error: "先在「設定」填目標比例，才能依比例分配。" };
  const gaps = withT.map((g) => ({ g, gap: Math.max(0, g.target * total - g.mv) }));
  const sum = gaps.reduce((a, x) => a + x.gap, 0);
  const rows = [];
  for (const { g, gap } of gaps) {
    const alloc = sum ? amount * gap / sum : amount * g.target / withT.reduce((a, x) => a + x.target, 0);
    if (alloc < 1) continue;
    // buy the group's first holding listed in settings
    const pick = g.rows.find((r) => r.last) || null;
    if (!pick) continue;
    const feeOf = (v) => (v ? Math.max(1, Math.floor(v * 0.001425 * state.discount)) : 0);
    let shares = Math.floor(alloc / (pick.last * (1 + 0.001425 * state.discount)));
    while (shares > 0 && shares * pick.last + feeOf(shares * pick.last) > alloc) shares--;
    const value = shares * pick.last;
    const fee = feeOf(value);
    rows.push({ group: g.name, name: pick.name, code: pick.code, price: pick.last, shares, value, fee });
  }
  return { rows, left: amount - rows.reduce((a, r) => a + r.value + r.fee, 0) };
}

// ---------- rendering ----------
function spark(arr, w = 320, h = 64) {
  const v = arr.map((x, i) => [i, x]).filter(([, x]) => x != null);
  if (v.length < 2) return "";
  const xs = v.map(([i]) => i), ys = v.map(([, y]) => y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const X = (i) => ((i - x0) / (x1 - x0 || 1)) * (w - 4) + 2;
  const Y = (y) => h - 4 - ((y - y0) / (y1 - y0 || 1)) * (h - 8);
  const d = v.map(([i, y], k) => `${k ? "L" : "M"}${X(i).toFixed(1)},${Y(y).toFixed(1)}`).join("");
  const up = ys[ys.length - 1] >= ys[0];
  return `<svg class="spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" role="img"
    aria-label="走勢"><path d="${d}" fill="none" stroke="var(${up ? "--up" : "--down"})"
    stroke-width="2" vector-effect="non-scaling-stroke" stroke-linejoin="round"/></svg>`;
}

// institutional trading for one holding (TWSE T86, shares → 張)
function lots(x) {
  const v = x / 1000, a = Math.abs(v);
  const t = a >= 10 ? nf0.format(Math.round(a)) : a.toFixed(a >= 1 ? 1 : 2).replace(/\.?0+$/, "") || "0";
  return (v > 0 ? "+" : v < 0 ? "−" : "") + t;
}
function instLine(code) {
  const I = M.inst;
  if (!I || !I.today || !I.today[code]) return "";
  const [fb, fs, fn, tb, ts, tn, dn, tot] = I.today[code];
  const h = (I.hist && I.hist[code]) || [];
  let streak = 0;
  for (let i = h.length - 1; i >= 0; i--) {
    const v = h[i] && h[i][0];
    if (!v) break;
    const sg = Math.sign(v);
    if (!streak || Math.sign(streak) === sg) streak += sg; else break;
  }
  const stale = I.date !== M.dates[M.dates.length - 1] ? `（${md(I.date)}）` : "";
  const b = (x) => `<b class="${cls(x)}">${lots(x)}</b>`;
  return `<details class="inst">
    <summary>法人${stale}：外資 ${b(fn)}・投信 ${b(tn)}・自營 ${b(dn)} 張${Math.abs(streak) >= 2 ? `<span class="streak">外資連${streak > 0 ? "買" : "賣"} ${Math.abs(streak)} 天</span>` : ""}</summary>
    <div>外資（不含外資自營商）買進 ${lots(fb).replace("+", "")} 張、賣出 ${lots(fs).replace("+", "")} 張</div>
    <div>投信 買進 ${lots(tb).replace("+", "")} 張、賣出 ${lots(ts).replace("+", "")} 張</div>
    <div>自營商 買賣超 ${lots(dn)} 張・三大法人合計 ${b(tot)} 張</div>
  </details>`;
}

// The data job runs on weekdays at 16:37 Taipei time (app.yml); say when the next one is.
function nextUpdate() {
  const now = new Date(Date.now() + 8 * 3600e3);          // Taipei wall clock in UTC fields
  const d = new Date(now);
  const after = now.getUTCHours() * 60 + now.getUTCMinutes() >= 16 * 60 + 45;
  if (after) d.setUTCDate(d.getUTCDate() + 1);
  while (d.getUTCDay() === 0 || d.getUTCDay() === 6) d.setUTCDate(d.getUTCDate() + 1);
  const same = d.getUTCDate() === now.getUTCDate();
  return `${same ? "今天" : `${d.getUTCMonth() + 1}/${d.getUTCDate()}`} 16:40 左右（收盤後一天一次）`;
}

function render() {
  if (!M) return;
  const P = positions(), G = groups(P.rows, P.total), mk = marketView();
  $("#asof").textContent = !Q ? `${mk.date} 收盤資料・下次更新 ${nextUpdate()}`
    : Q.live ? (marketOpenNow() ? `即時報價 ${Q.time}・開盤時每分鐘自動更新` : `今日收盤價（${Q.time}）・收盤資料約 16:40 更新`)
    : `盤中報價 ${Q.date.slice(5).replace("-", "/")} ${Q.time.slice(0, 5)}・不是即時（未設定即時報價網址）`;

  // summary
  const dayPL = P.rows.reduce((a, r) => a + r.dayPL, 0);
  const upl = P.rows.reduce((a, r) => a + (r.upl || 0), 0);
  const cost = P.rows.reduce((a, r) => a + (r.cost ? r.cost * r.shares : 0), 0);
  $("#summary").innerHTML = P.rows.length ? `
    <h2>今日損益${Q ? "（盤中）" : ""}</h2>
    <div class="big num ${cls(dayPL)}">${signed(dayPL)}</div>
    <div class="kpis">
      <div class="kpi"><div class="l">總市值</div><div class="v num">${money(P.total)}</div></div>
      <div class="kpi"><div class="l">今日</div><div class="v num ${cls(dayPL)}">${pct(P.total - dayPL ? dayPL / (P.total - dayPL) : 0)}</div></div>
      <div class="kpi"><div class="l">未實現</div><div class="v num ${cls(upl)}">${signed(upl)}${cost ? `<span class="sub"> ${pct(upl / cost, 1)}</span>` : ""}</div></div>
    </div>` : `<h2>還沒有持股</h2><p class="hint">按右上角「設定」輸入持股，或用備份文字還原。</p>`;

  // actions
  $("#actions").innerHTML = `<h2>今天可以注意的事</h2>` + actions(P, G, mk).map((a) =>
    `<div class="act"><span class="tag ${a.warn ? "warn" : ""}">${a.tag}</span><div>${esc(a.text)}</div></div>`).join("");

  // holdings
  $("#holdings").innerHTML = `<h2>持股</h2>` + (P.rows.length ? P.rows.sort((a, b) => b.mv - a.mv).map((r) => `
    <div class="h">
      <div class="name">${esc(r.name)}<span class="code">${esc(r.code)}</span></div>
      <div class="px num ${cls(r.chg)}">${px(r.last)} <span class="sub ${cls(r.chg)}">${pct(r.chg)}</span></div>
      <div class="meta">${nf0.format(r.shares)} 股・佔 ${(r.w * 100).toFixed(1)}%${r.fresh ? "" : "・今日無成交"}</div>
      <div class="meta right num">今日 <b class="${cls(r.dayPL)}">${signed(r.dayPL)}</b>・未實現 <b class="${cls(r.uplPct)}">${pct(r.uplPct, 1)}</b></div>
      ${instLine(r.code)}
      <div class="bar"><i style="width:${(r.w * 100).toFixed(1)}%"></i></div>
    </div>`).join("") : `<div class="empty">尚未設定。</div>`) +
    (G.length > 1 ? `<table class="out"><tr><th>類別</th><th>佔比</th><th>目標</th></tr>` + G.map((g) =>
      `<tr><td>${esc(g.name)}</td><td class="num">${(g.w * 100).toFixed(1)}%</td><td class="num">${g.target == null ? "–" : (g.target * 100).toFixed(0) + "%"}</td></tr>`).join("") + `</table>` : "");

  // market
  const f = mk.flow, yi = (x) => (x / 1e8).toFixed(1);
  $("#market").innerHTML = `<h2>大盤</h2>
    <div class="mk">
      <div class="l">加權指數</div><div class="v num ${cls(mk.chg)}">${nf2.format(mk.last)} <span class="sub ${cls(mk.chg)}">${pct(mk.chg)}</span></div>
    </div>
    ${spark(M.index.slice(-120))}
    <div class="mk">
      <div class="l">20 日均線</div><div class="v num">${mk.ma20 ? nf0.format(mk.ma20) + (mk.last >= mk.ma20 ? "（指數在上）" : "（指數在下）") : "–"}</div>
      <div class="l">60 日均線</div><div class="v num">${mk.ma60 ? nf0.format(mk.ma60) + (mk.last >= mk.ma60 ? "（指數在上）" : "（指數在下）") : "–"}</div>
      <div class="l">距近 120 日高點</div><div class="v num">${mk.high120 ? pct(mk.last / mk.high120 - 1, 1) : "–"}</div>
      ${f ? `<div class="l">外資買賣超</div><div class="v num ${cls(f.foreign)}">${f.foreign > 0 ? "+" : ""}${yi(f.foreign)} 億${mk.streak ? `（連${mk.streak > 0 ? "買" : "賣"} ${Math.abs(mk.streak)} 天）` : ""}</div>
      <div class="l">投信</div><div class="v num ${cls(f.trust)}">${f.trust > 0 ? "+" : ""}${yi(f.trust)} 億</div>
      <div class="l">自營商</div><div class="v num ${cls(f.dealer)}">${f.dealer > 0 ? "+" : ""}${yi(f.dealer)} 億</div>` : `<div class="l">三大法人</div><div class="v">今天尚無資料</div>`}
    </div>`;

  // news
  $("#news").innerHTML = `<h2>新聞（近兩天，依關鍵字）</h2>` + ((M.news || []).slice(0, 12).map((n) => `
    <a class="n" href="${esc(n.link)}" target="_blank" rel="noopener">
      <div>${esc(n.title)}</div>
      <div class="meta">${esc(n.source || "")}・${md(n.time.slice(0, 10))} ${n.time.slice(11, 16)}・${esc(n.query)}</div>
    </a>`).join("") || `<div class="empty">沒有抓到新聞。</div>`);

  $("#foot").innerHTML = `資料：${esc(M.source)}${Q ? "；" + esc(Q.source) : ""}。僅供參考，不是投資建議。股利、手續費、稅金未計入損益。`;
  $("#calc").onclick = () => {
    const amt = +($("#amount").value || "").replace(/[^\d.]/g, "");
    if (!amt) return;
    const r = contribution(amt, P, G);
    $("#contrib-out").innerHTML = r.error ? `<p class="hint">${r.error}</p>` :
      `<table class="out"><tr><th>標的</th><th>股數</th><th>金額</th><th>手續費</th></tr>` +
      r.rows.map((x) => `<tr><td>${esc(x.name)}<div class="sub">${esc(x.group)}・${px(x.price)}</div></td>
        <td class="num">${nf0.format(x.shares)}</td><td class="num">${money(x.value)}</td><td class="num">${x.fee}</td></tr>`).join("") +
      `</table><p class="hint">剩餘約 NT$${money(r.left)}。依昨天收盤價估算，買在每類第一檔持股；零股手續費最低 1 元。</p>`;
  };
}

// ---------- market indicators ----------
// Status labels appear only where the threshold has a published source (noted per card);
// every other card shows where today's value sits in its own recent history.
function pctRank(arr, x) {
  const v = arr.filter((a) => a != null && isFinite(a));
  if (!v.length || x == null) return null;
  return v.filter((a) => a <= x).length / v.length;
}
function breadthSeries() {                // share of stocks above their 60-day average, by day
  const codes = Object.keys(M.closes), n = M.dates.length, out = [];
  for (let t = 59; t < n; t++) {
    let above = 0, total = 0;
    for (const c of codes) {
      const s = M.closes[c];
      if (s[t] == null) continue;
      const w = s.slice(t - 59, t + 1).filter((x) => x != null);
      if (w.length < 50) continue;
      const m = w.reduce((a, b) => a + b, 0) / w.length;
      total++; if (s[t] > m) above++;
    }
    out.push([M.dates[t], total ? above / total : null]);
  }
  return out;
}
function biasSeries() {                   // index vs its 60-day average
  const out = [];
  for (let t = 59; t < M.index.length; t++) {
    const w = M.index.slice(t - 59, t + 1);
    out.push([M.index_dates[t], M.index[t] / (w.reduce((a, b) => a + b, 0) / 60) - 1]);
  }
  return out;
}
function foreign5() {
  const f = M.flows || [], out = [];
  for (let i = 4; i < f.length; i++) out.push([f[i].date, f.slice(i - 4, i + 1).reduce((a, r) => a + r.foreign, 0)]);
  return out;
}

function gauge({ min, max, zones = [], marker, lines = [], ticks = [] }) {
  const P = (x) => Math.max(0, Math.min(100, ((x - min) / (max - min || 1)) * 100));
  const track = zones.length
    ? zones.map((z) => `<span class="z-${z.tone}" style="width:${(P(z.to) - P(z.from)).toFixed(2)}%"></span>`).join("")
    : `<span class="z-none" style="width:100%"></span>`;
  return `<div class="gauge"><div class="track">${track}</div>
    ${lines.map((l) => `<i class="line" style="left:${P(l).toFixed(2)}%"></i>`).join("")}
    ${marker == null ? "" : `<i class="marker" style="left:${P(marker).toFixed(2)}%"></i>`}
    </div><div class="ticks">${ticks.map((t) => `<span style="left:${P(t.at).toFixed(2)}%">${esc(t.label)}</span>`).join("")}</div>`;
}

function quantile(vals, q) {
  const v = [...vals].sort((x, y) => x - y);
  const i = (v.length - 1) * q, lo = Math.floor(i), hi = Math.ceil(i);
  return v[lo] + (v[hi] - v[lo]) * (i - lo);
}
// Statistical position only: the lowest / highest 10% of the card's own recent history.
// It says how unusual today is, not whether it is safe; the card says so.
const LOW_Q = 0.10, HIGH_Q = 0.90, MIN_OBS = 20;
function relState(vals, x) {
  if (vals.length < MIN_OBS) return { text: "資料累積中", tone: "none", zones: [] };
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const q1 = quantile(vals, LOW_Q), q9 = quantile(vals, HIGH_Q);
  const zones = [{ from: lo, to: q1, tone: "calm" }, { from: q1, to: q9, tone: "none" }, { from: q9, to: hi, tone: "warn" }];
  const st = x <= q1 ? ["偏低", "calm"] : x >= q9 ? ["偏高", "warn"] : ["正常", "none"];
  return { text: st[0], tone: st[1], zones, q1, q9 };
}
const RULE = `標示依據：排在近期最低 ${LOW_Q * 100}% 標「偏低」、最高 ${100 - HIGH_Q * 100}% 標「偏高」，其餘「正常」。這是和自己過去比的統計位置，不是安全或危險的門檻。`;

function historyCard({ title, series, fmt, unit = "", desc, low, high, src, window = 120 }) {
  const s = series.filter((r) => r[1] != null).slice(-window);
  if (!s.length) return "";
  const vals = s.map((r) => r[1]), last = vals[vals.length - 1];
  const lo = Math.min(...vals), hi = Math.max(...vals), rank = pctRank(vals, last);
  const st = relState(vals, last);
  const meaning = st.text === "偏低" ? low : st.text === "偏高" ? high : "";
  return `<section class="card ic">
    <div class="ic-head"><h3>${esc(title)}</h3><span class="chip t-${st.tone}">${st.text}</span></div>
    <div class="val num">${fmt(last)}<small>${esc(unit)}・${md(s[s.length - 1][0])}</small></div>
    ${gauge({ min: lo, max: hi, marker: last, zones: st.zones, ticks: [{ at: lo, label: `最低 ${fmt(lo)}` }, { at: hi, label: `最高 ${fmt(hi)}` }] })}
    <div class="desc">${esc(desc)}近 ${s.length} 個交易日中排第 ${Math.round(rank * 100)} 百分位。${meaning ? `<br><b>${st.text}代表：</b>${esc(meaning)}` : ""}</div>
    <div class="src">${RULE} 資料：${esc(src)}</div>
  </section>`;
}

function renderIndicators() {
  const I = M.ind || {}, cards = [];

  // 1. TAIEX VIX: 20 / 30 are the conventional levels quoted for VIX-style indices
  const vix = (I.vix || []);
  if (vix.length) {
    const [d, v] = vix[vix.length - 1], prev = vix.length > 1 ? vix[vix.length - 2][1] : null;
    const st = v < 20 ? ["平靜", "calm"] : v <= 30 ? ["警戒", "warn"] : ["恐慌", "alert"];
    const hi = Math.max(50, ...vix.map((r) => r[1])), lo = Math.min(10, ...vix.map((r) => r[1]));
    cards.push(`<section class="card ic">
      <div class="ic-head"><h3>恐慌指數（台指 VIX）</h3><span class="chip t-${st[1]}">${st[0]}</span></div>
      <div class="val num">${v.toFixed(2)}<small>${prev ? (v >= prev ? "▲" : "▼") + Math.abs(v - prev).toFixed(2) : ""}・${md(d)}</small></div>
      ${gauge({ min: lo, max: hi, marker: v, zones: [{ from: lo, to: 20, tone: "calm" }, { from: 20, to: 30, tone: "warn" }, { from: 30, to: hi, tone: "alert" }],
        ticks: [{ at: lo, label: lo.toFixed(0) }, { at: 20, label: "20" }, { at: 30, label: "30" }, { at: hi, label: hi.toFixed(0) }] })}
      ${spark(vix.slice(-120).map((r) => r[1]), 320, 44)}
      <div class="desc">期交所用台指選擇權報價算出的「市場預期未來 30 天波動」，越高代表越緊張。</div>
      <div class="src">門檻：低於 20 偏樂觀、高於 30 恐慌，是 VIX 類指數的市場慣用標準（源自美股 VIX）。資料：臺灣期貨交易所</div>
    </section>`);
  }

  // 2. NDC business-cycle signal: official five-colour bands (9–16 / 17–22 / 23–31 / 32–37 / 38–45)
  const sig = I.signal || [];
  if (sig.length) {
    const [ym, score, light] = sig[sig.length - 1];
    const bands = [[9, 16, "blue", "藍燈・低迷"], [17, 22, "yblue", "黃藍燈・注意"], [23, 31, "green", "綠燈・穩定"],
                   [32, 37, "yred", "黃紅燈・注意"], [38, 45, "red", "紅燈・熱絡"]];
    const b = bands.find((x) => score >= x[0] && score <= x[1]) || bands[2];
    cards.push(`<section class="card ic">
      <div class="ic-head"><h3>景氣對策信號（國發會）</h3><span class="chip t-${b[2]}">${b[3]}</span></div>
      <div class="val num">${score}<small>分・${esc(ym.replace("-", " 年 "))} 月・${esc(light)}燈</small></div>
      ${gauge({ min: 9, max: 45, marker: score, zones: bands.map((x, i) => ({ from: i ? bands[i - 1][1] : 9, to: x[1], tone: x[2] })),
        ticks: [{ at: 9, label: "9" }, { at: 16.5, label: "17" }, { at: 22.5, label: "23" }, { at: 31.5, label: "32" }, { at: 37.5, label: "38" }, { at: 45, label: "45" }] })}
      <div class="desc">9 項經濟指標（含股價、出口、工業生產等）各給 1–5 分加總，每月 27 日前後公布上個月的分數，反映的是整體景氣，不是股市本身。</div>
      <div class="src">門檻：國發會官方燈號區間。資料：國家發展委員會「景氣指標及燈號」</div>
    </section>`);
  }

  // 3. Whole-market margin maintenance ratio (official) against the 120 % call line
  const keep = I.keep || [];
  if (keep.length) {
    const [d, v] = keep[keep.length - 1];
    const hi = Math.max(250, ...keep.map((r) => r[1]));
    const kst = relState(keep.slice(-120).map((r) => r[1]), v);
    cards.push(`<section class="card ic">
      <div class="ic-head"><h3>融資維持率（全市場）</h3><span class="chip t-${kst.tone}">${kst.text}</span></div>
      <div class="val num">${v.toFixed(2)}<small>%・距追繳線 ${(v - 120).toFixed(1)} 個百分點</small></div>
      ${gauge({ min: 100, max: hi, marker: v, lines: [120], ticks: [{ at: 100, label: "100%" }, { at: hi, label: hi.toFixed(0) + "%" }] })}
      <div class="sub">虛線＝個人帳戶追繳線 120%</div>
      ${spark(keep.slice(-120).map((r) => r[1]), 320, 44)}
      <div class="desc">證交所公布的全市場信用交易整戶擔保維持率。個人帳戶低於 120% 才會被追繳（2026/11/24 起，之前是 130%）。這是全市場平均，不代表任何一個帳戶的狀況；看盤軟體的估算常比官方數字低很多。</div>
      <div class="src">追繳線：證券商融資融券業務規定。沒有公認的「全市場安全線」，右上標示是統計位置：${RULE} 資料：臺灣證券交易所臺股儀表板（${md(d)}）</div>
    </section>`);
  }

  // 4. Put/call ratio: interpretations conflict, so the value is shown without a label
  const pcr = I.pcr || [];
  if (pcr.length) {
    const s = pcr.slice(-120), [d, vol, oi] = s[s.length - 1];
    const ois = s.map((r) => r[2]), lo = Math.min(...ois), hi = Math.max(...ois);
    const pst = relState(ois, oi);
    cards.push(`<section class="card ic">
      <div class="ic-head"><h3>選擇權 Put/Call 比</h3><span class="chip t-${pst.tone}">${pst.text}</span></div>
      <div class="val num">${oi.toFixed(1)}<small>%（未平倉）・成交量比 ${vol.toFixed(1)}%</small></div>
      ${gauge({ min: lo, max: hi, marker: oi, zones: pst.zones, lines: lo < 100 && hi > 100 ? [100] : [], ticks: [{ at: lo, label: `最低 ${lo.toFixed(0)}` }, { at: hi, label: `最高 ${hi.toFixed(0)}` }] })}
      <div class="desc">台指選擇權賣權（Put）÷ 買權（Call）。解讀說法互相矛盾：一派認為選擇權賣方多是法人，未平倉比大於 100% 代表趨勢偏多；另一派認為比值大於 1 代表看空情緒較濃。</div>
      <div class="src">解讀有分歧，右上只標統計位置，不判斷多空：${RULE} 資料：臺灣期貨交易所（${md(d)}）</div>
    </section>`);
  }

  // 5–8: no published thresholds
  cards.push(historyCard({ title: "市場寬度", series: breadthSeries(), fmt: (x) => (x * 100).toFixed(0), unit: "% 站上 60 日均線",
    desc: "全部上市股票裡，收盤價高於自己 60 日均線的比例。", low: "大部分股票都跌到均線以下，是全面性的弱，不只是權值股。", high: "大部分股票都在均線以上，是全面性的強。", src: "臺灣證券交易所每日收盤行情（自行計算）" }));
  cards.push(historyCard({ title: "指數乖離", series: biasSeries(), fmt: (x) => (x > 0 ? "+" : "") + (x * 100).toFixed(1), unit: "% 相對 60 日均線",
    desc: "加權指數距離自己 60 日平均價的百分比。", low: "指數跌得比平常深。", high: "指數漲得比平常急。", src: "臺灣證券交易所（自行計算）", window: 250 }));
  cards.push(historyCard({ title: "成交值", series: (I.turnover || []), fmt: (x) => nf0.format(x / 1e8), unit: " 億元",
    desc: "上市股票當日成交金額。", low: "交易比平常冷清。", high: "交易比平常熱絡。", src: "臺灣證券交易所每日市場成交資訊", window: 250 }));
  cards.push(historyCard({ title: "外資近 5 日買賣超", series: foreign5(), fmt: (x) => (x > 0 ? "+" : "") + nf0.format(x / 1e8), unit: " 億元",
    desc: "外資及陸資最近 5 個交易日的買賣超合計。", low: "外資賣超的規模比平常大。", high: "外資買超的規模比平常大。", src: "臺灣證券交易所三大法人買賣金額統計（自行計算）", window: 60 }));

  $("#ind-cards").innerHTML = cards.join("") || `<p class="hint">指標資料還沒產生，下一次收盤更新後就會出現。</p>`;
}

function bindTabs() {
  let tab = "main";
  try { tab = localStorage.getItem(KEY + ".tab") || "main"; } catch { /* ignore */ }
  const show = (t) => {
    document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === t)));
    $("#main").hidden = t !== "main"; $("#ind").hidden = t !== "ind";
    try { localStorage.setItem(KEY + ".tab", t); } catch { /* ignore */ }
    if (t === "ind" && M) renderIndicators();
  };
  document.querySelectorAll(".tabs button").forEach((b) => { b.onclick = () => show(b.dataset.tab); });
  show(tab);
  return show;
}

// ---------- settings ----------
function groupNames() {
  return [...new Set(state.holdings.map((h) => h.group || "未分類"))];
}
function renderSettings() {
  const rows = state.holdings.length ? state.holdings : [{ code: "", shares: "", cost: "", group: "" }];
  $("#h-rows").innerHTML = `<div class="hrow hhead"><span>代號</span><span>股數</span><span>成本均價</span><span>類別</span><span></span></div>` +
    rows.map((h, i) => `<div class="hrow" data-i="${i}">
      <input data-k="code" value="${esc(h.code || "")}" placeholder="0050" inputmode="text" aria-label="代號">
      <input data-k="shares" value="${esc(h.shares || "")}" inputmode="numeric" aria-label="股數">
      <input data-k="cost" value="${esc(h.cost || "")}" inputmode="decimal" aria-label="成本均價">
      <input data-k="group" value="${esc(h.group || "")}" placeholder="指數ETF" list="glist" aria-label="類別">
      <button type="button" data-del="${i}" aria-label="刪除">✕</button></div>`).join("") +
    `<datalist id="glist">${groupNames().map((g) => `<option value="${esc(g)}">`).join("")}</datalist>`;
  $("#targets").innerHTML = groupNames().map((g) =>
    `<label class="field">${esc(g)}<input data-t="${esc(g)}" value="${esc(state.targets[g] ?? "")}" inputmode="decimal" placeholder="例如 85"></label>`).join("") ||
    `<p class="hint">先輸入持股和類別。</p>`;
  $("#t-drift").value = state.drift; $("#t-drop").value = state.drop;
  $("#t-exdiv").value = state.exdivDays; $("#t-disc").value = state.discount;
  $("#t-relay").value = state.relay || "";
}
function readSettings() {
  state.holdings = [...document.querySelectorAll("#h-rows .hrow[data-i]")].map((row) => {
    const o = {};
    row.querySelectorAll("input").forEach((el) => { o[el.dataset.k] = el.value.trim(); });
    return { code: o.code.toUpperCase(), shares: +o.shares || 0, cost: +o.cost || 0, group: o.group || "未分類" };
  }).filter((h) => h.code);
  document.querySelectorAll("#targets input").forEach((el) => {
    state.targets[el.dataset.t] = el.value.trim() === "" ? null : +el.value;
  });
  state.drift = +$("#t-drift").value || DEFAULTS.drift;
  state.drop = +$("#t-drop").value || DEFAULTS.drop;
  state.exdivDays = +$("#t-exdiv").value || DEFAULTS.exdivDays;
  state.discount = +$("#t-disc").value || DEFAULTS.discount;
  state.relay = $("#t-relay").value.trim();
  save();
}
function bindSettings() {
  const dlg = $("#settings");
  $("#open-settings").onclick = () => { renderSettings(); dlg.showModal(); };
  dlg.addEventListener("close", async () => { readSettings(); await loadQuotes(); render(); });
  $("#h-rows").addEventListener("change", () => { readSettings(); renderSettings(); });
  $("#h-rows").addEventListener("click", (e) => {
    const i = e.target.dataset.del;
    if (i == null) return;
    readSettings(); state.holdings.splice(+i, 1); save(); renderSettings();
  });
  $("#add-row").onclick = () => {
    readSettings(); state.holdings.push({ code: "", shares: "", cost: "", group: "" });
    renderSettings();
    const inputs = document.querySelectorAll("#h-rows .hrow[data-i] input[data-k=code]");
    inputs[inputs.length - 1]?.focus();
  };
  $("#export").onclick = async () => {
    readSettings();
    const text = JSON.stringify(state);
    $("#backup").value = text;
    try { await navigator.clipboard.writeText(text); $("#backup-msg").textContent = "已複製，可以貼到記事本或傳給自己。"; }
    catch { $("#backup-msg").textContent = "請手動複製上面的文字。"; }
  };
  $("#import").onclick = () => {
    try {
      const s = JSON.parse($("#backup").value);
      if (!Array.isArray(s.holdings)) throw new Error("缺少 holdings");
      state = { ...DEFAULTS, ...s }; save(); renderSettings();
      $("#backup-msg").textContent = `已還原 ${state.holdings.length} 檔持股。`;
    } catch (e) { $("#backup-msg").textContent = "格式不對：" + e.message; }
  };
}

async function loadQuotes() {
  // intraday prices are used only when they are from a day after the latest close in market.json
  const newer = (q) => q && q.q && q.date && q.date > M.dates[M.dates.length - 1];
  const codes = [...new Set(state.holdings.map((h) => h.code).filter(Boolean))];
  if (relayUrl() && codes.length) {
    try {          // live, through the owner's own Worker: only these codes are sent there
      const r = await fetch(`${relayUrl()}/quote?codes=${codes.join(",")}`, { cache: "no-store" });
      const q = r.ok ? await r.json() : null;
      if (newer(q)) { q.live = true; Q = q; return; }
    } catch { /* fall back to the snapshot */ }
  }
  try {
    const r = await fetch("quotes.json", { cache: "no-cache" });
    const q = r.ok ? await r.json() : null;
    if (newer(q)) Q = q;
  } catch { /* none outside market hours */ }
}

function marketOpenNow() {               // Taipei 09:00–13:35 on weekdays
  const t = new Date(Date.now() + 8 * 3600e3), m = t.getUTCHours() * 60 + t.getUTCMinutes();
  return t.getUTCDay() >= 1 && t.getUTCDay() <= 5 && m >= 9 * 60 && m <= 13 * 60 + 35;
}
function startLiveRefresh() {
  setInterval(async () => {
    if (!M || !relayUrl() || document.hidden || !marketOpenNow()) return;
    await loadQuotes();
    render();
    if (!$("#ind").hidden) renderIndicators();
  }, 60e3);
  document.addEventListener("visibilitychange", async () => {
    if (!document.hidden && M && relayUrl()) { await loadQuotes(); render(); }
  });
}

// ---------- boot ----------
async function boot() {
  bindSettings();
  const showTab = bindTabs();
  try {
    const r = await fetch("market.json", { cache: "no-cache" });
    if (!r.ok) throw new Error(r.status);
    M = await r.json();
    await loadQuotes();
    render();
    if (!$("#ind").hidden) showTab("ind");
    startLiveRefresh();
  } catch (e) {
    $("#asof").textContent = "抓不到市場資料（" + e.message + "），請稍後再試。";
  }
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
}
boot();
