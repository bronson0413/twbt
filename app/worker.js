// Cloudflare Worker for 台股日報 (free plan is enough).
//
// 1. GET /quote?codes=0050,2881  → live quotes from the TWSE market information system
//    for just those codes, with CORS for the app's GitHub Pages origin. The phone asks
//    when the app is open, so prices are as fresh as TWSE's own feed (a few seconds).
// 2. Cron trigger (set "40 8 * * 1-5", i.e. 16:40 Taipei) → asks GitHub to run the
//    daily data workflow (app.yml) on time; GitHub's own schedule can be hours late.
//
// Settings → Variables: GH_REPO = "owner/repo", ALLOWED_ORIGIN = "https://owner.github.io"
// Settings → Secrets:   GH_TOKEN = fine-grained token, this repo only, Actions: read and write

const MIS = "https://mis.twse.com.tw/stock/api/getStockInfo.jsp";

function num(s) {
  const v = parseFloat(String(s ?? "").replace(/,/g, ""));
  return v > 0 ? v : null;
}

// last trade; between trades MIS shows "-", so fall back to the best bid / ask
function lastPrice(m) {
  const z = num(m.z);
  if (z) return z;
  const bid = num(String(m.b || "").split("_")[0]), ask = num(String(m.a || "").split("_")[0]);
  if (bid && ask) return Math.round(((bid + ask) / 2) * 10000) / 10000;
  return bid || ask || num(m.o);
}

async function quote(codes) {
  const ch = ["tse_t00.tw", ...codes.flatMap((c) => [`tse_${c}.tw`, `otc_${c}.tw`])];
  const url = `${MIS}?ex_ch=${encodeURIComponent(ch.join("|"))}&json=1&delay=0&_=${Date.now()}`;
  const r = await fetch(url, {
    headers: { "User-Agent": "Mozilla/5.0 (compatible; twbt-worker)", Referer: "https://mis.twse.com.tw/stock/" },
  });
  if (!r.ok) throw new Error(`MIS ${r.status}`);
  const j = await r.json();
  const out = { date: null, time: null, index: null, q: {}, source: "臺灣證券交易所基本市況報導（即時，約延遲數秒）" };
  for (const m of j.msgArray || []) {
    const prev = num(m.y), last = lastPrice(m);
    if (!prev || !last) continue;
    if (m.c === "t00") out.index = [last, prev];
    else out.q[m.c] = [last, prev];
    if (m.t && (!out.time || m.t > out.time)) out.time = m.t;
    if (m.d) out.date = `${m.d.slice(0, 4)}-${m.d.slice(4, 6)}-${m.d.slice(6, 8)}`;
  }
  return out;
}

export default {
  async fetch(request, env) {
    const cors = {
      "Access-Control-Allow-Origin": env.ALLOWED_ORIGIN || "*",
      "Access-Control-Allow-Methods": "GET, OPTIONS",
      "Cache-Control": "no-store",
      Vary: "Origin",
    };
    if (request.method === "OPTIONS") return new Response(null, { headers: cors });
    const url = new URL(request.url);
    if (url.pathname === "/quote") {
      const codes = (url.searchParams.get("codes") || "").split(",").map((s) => s.trim().toUpperCase())
        .filter((c) => /^[0-9A-Z]{4,6}$/.test(c)).slice(0, 30);
      try {
        return Response.json(await quote(codes), { headers: cors });
      } catch (e) {
        return Response.json({ error: String(e) }, { status: 502, headers: cors });
      }
    }
    if (url.pathname === "/health") {
      return Response.json({ ok: true, repo: env.GH_REPO || null, token: Boolean(env.GH_TOKEN) }, { headers: cors });
    }
    return new Response("台股日報 quote relay: /quote?codes=0050,2881", { headers: cors });
  },

  async scheduled(event, env, ctx) {
    if (!env.GH_TOKEN || !env.GH_REPO) return;
    ctx.waitUntil(fetch(`https://api.github.com/repos/${env.GH_REPO}/actions/workflows/app.yml/dispatches`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.GH_TOKEN}`,
        Accept: "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "twbt-worker",
      },
      body: JSON.stringify({ ref: "main" }),
    }));
  },
};
