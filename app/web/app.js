"use strict";
// 台股日報: market.json (public TWSE data, rebuilt after each close) + holdings kept
// only in this browser's localStorage. Nothing about the holdings is sent anywhere.

const KEY = "twapp.v1";
const DEFAULTS = {
  holdings: [],                       // {code, shares, cost, group}
  targets: {},                        // group -> target %
  drift: 5, drop: 3, exdivDays: 14, discount: 0.65,
};
const $ = (s) => document.querySelector(s);
let state = load();
let M = null;                          // market.json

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
    const { last, prev, fresh } = lastTwo(series);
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
  const last = idx[n - 1], prev = idx[n - 2];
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
    out.push({ tag: "大跌", warn: true, text: `今天跌超過 ${state.drop}%：` +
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

function render() {
  if (!M) return;
  const P = positions(), G = groups(P.rows, P.total), mk = marketView();
  $("#asof").textContent = `收盤資料 ${mk.date}・更新 ${M.updated.slice(5, 16).replace("T", " ")}`;

  // summary
  const dayPL = P.rows.reduce((a, r) => a + r.dayPL, 0);
  const upl = P.rows.reduce((a, r) => a + (r.upl || 0), 0);
  const cost = P.rows.reduce((a, r) => a + (r.cost ? r.cost * r.shares : 0), 0);
  $("#summary").innerHTML = P.rows.length ? `
    <h2>今日損益</h2>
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

  $("#foot").innerHTML = `資料：${esc(M.source)}。僅供參考，不是投資建議。股利、手續費、稅金未計入損益。`;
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
  save();
}
function bindSettings() {
  const dlg = $("#settings");
  $("#open-settings").onclick = () => { renderSettings(); dlg.showModal(); };
  dlg.addEventListener("close", () => { readSettings(); render(); });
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

// ---------- boot ----------
async function boot() {
  bindSettings();
  try {
    const r = await fetch("market.json", { cache: "no-cache" });
    if (!r.ok) throw new Error(r.status);
    M = await r.json();
    render();
  } catch (e) {
    $("#asof").textContent = "抓不到市場資料（" + e.message + "），請稍後再試。";
  }
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
}
boot();
