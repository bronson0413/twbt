"""Build market.json for the phone app from TWSE open data.

Runs on GitHub Actions after each trading day's close. Everything here is
public data from the Taiwan Stock Exchange (Open Government Data License),
so it can be published; nothing about anyone's holdings is involved. The app
combines this file with holdings that never leave the phone.

    python app/build_market.py --prev https://<user>.github.io/<repo>/market.json --out site

History (closes for every listed security, index levels, institutional flows)
is carried forward from the previously published file; when there is none, the
last ~190 calendar days are fetched once.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import io
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from email.utils import parsedate_to_datetime
from pathlib import Path

TWSE = "https://www.twse.com.tw/rwd/zh"
UA = {"User-Agent": "Mozilla/5.0 (twbt market app; github.com/bronson0413/twbt)"}
KEEP_DAYS = 130          # trading days of closes kept per security (MA60 + 120-day high)
KEEP_INDEX = 260         # trading days of index history
TPE = dt.timezone(dt.timedelta(hours=8))
NEWS_QUERIES = ("台股", "台積電", "外資 台股", "金控", "0050")


# -- fetching -----------------------------------------------------------------

def get(url: str, retries: int = 3, pause: float = 3.0) -> bytes:
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return r.read()
        except Exception:  # noqa: BLE001 - network errors of any kind: retry, then give up
            if k == retries - 1:
                raise
            time.sleep(pause * (k + 1))
    raise RuntimeError("unreachable")


def get_json(url: str) -> dict:
    time.sleep(2.5)       # TWSE blocks clients that ask more than a few times per 5 seconds
    return json.loads(get(url).decode("utf-8"))


# -- parsing (pure functions, tested with fixtures) ---------------------------

def num(s) -> float | None:
    """'23,456.78' → 23456.78; '--', '', 'X0.00' and the like → None."""
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    s = re.sub(r"<[^>]*>", "", str(s)).replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def sign(s) -> int:
    """The '漲跌(+/-)' column holds HTML like '<p style= color:red>+</p>'."""
    s = re.sub(r"<[^>]*>", "", str(s or "")).strip()
    return -1 if s.startswith("-") else 1


def _tables(payload: dict) -> list[dict]:
    """Both the current ('tables': [...]) and the older ('fields9'/'data9') layouts."""
    if payload.get("tables"):
        return [t for t in payload["tables"] if t.get("fields") and t.get("data") is not None]
    out = []
    for k, v in payload.items():
        m = re.fullmatch(r"fields(\d*)", k)
        if m and isinstance(v, list):
            out.append({"title": payload.get(f"title{m.group(1)}", ""), "fields": v,
                        "data": payload.get(f"data{m.group(1)}", [])})
    return out


def _col(fields: list[str], *names: str) -> int | None:
    for n in names:
        for i, f in enumerate(fields):
            if n in f:
                return i
    return None


def parse_mi_index(payload: dict) -> dict | None:
    """One trading day: index level and every security's close. None if no trading."""
    if payload.get("stat") != "OK":
        return None
    day = payload.get("date")
    index = None
    closes: dict[str, float] = {}
    names: dict[str, str] = {}
    for t in _tables(payload):
        f = t["fields"]
        ci, cc = _col(f, "證券代號"), _col(f, "收盤價")
        if ci is not None and cc is not None:
            cn = _col(f, "證券名稱")
            for row in t["data"]:
                code = str(row[ci]).strip()
                px = num(row[cc])
                if px:
                    closes[code] = px
                    if cn is not None:
                        names[code] = str(row[cn]).strip()
            continue
        ii, ic = _col(f, "指數"), _col(f, "收盤指數")
        if ii is not None and ic is not None:
            for row in t["data"]:
                if str(row[ii]).strip() == "發行量加權股價指數":
                    index = num(row[ic])
    if not closes or index is None or not day:
        return None
    return {"date": f"{day[:4]}-{day[4:6]}-{day[6:8]}", "index": index, "closes": closes,
            "names": names}


def parse_bfi82u(payload: dict) -> dict | None:
    """Institutional net buying (NT$) for the day: foreign, trust, dealer, total."""
    if payload.get("stat") != "OK":
        return None
    for t in _tables(payload):
        f = t["fields"]
        cn, cd = _col(f, "單位名稱"), _col(f, "買賣差額")
        if cn is None or cd is None:
            continue
        out = {"foreign": 0.0, "trust": 0.0, "dealer": 0.0, "total": None}
        for row in t["data"]:
            name, v = str(row[cn]), num(row[cd]) or 0.0
            if name.startswith("外資"):
                out["foreign"] += v
            elif name.startswith("投信"):
                out["trust"] += v
            elif name.startswith("自營商"):
                out["dealer"] += v
            elif name.startswith("合計"):
                out["total"] = v
        if out["total"] is None:
            out["total"] = out["foreign"] + out["trust"] + out["dealer"]
        return out
    return None


def roc_date(s: str) -> str | None:
    """'115年12月18日' or '115/12/18' → '2026-12-18'."""
    m = re.match(r"\s*(\d{2,3})\D+(\d{1,2})\D+(\d{1,2})", str(s))
    if not m:
        return None
    y, mo, d = (int(x) for x in m.groups())
    return f"{y + 1911:04d}-{mo:02d}-{d:02d}"


def parse_twt48u(payload: dict) -> list[dict]:
    """Upcoming ex-rights / ex-dividend dates."""
    if payload.get("stat") != "OK":
        return []
    out = []
    for t in _tables(payload):
        f = t["fields"]
        cd, cc = _col(f, "除權除息日期", "日期"), _col(f, "股票代號", "代號")
        if cd is None or cc is None:
            continue
        cn, ck, cash = _col(f, "名稱"), _col(f, "除權息"), _col(f, "現金股利")
        for row in t["data"]:
            date = roc_date(row[cd])
            if not date:
                continue
            out.append({"date": date, "code": str(row[cc]).strip(),
                        "name": str(row[cn]).strip() if cn is not None else "",
                        "kind": re.sub(r"<[^>]*>", "", str(row[ck])).strip() if ck is not None
                        else "", "cash": num(row[cash]) if cash is not None else None})
    return sorted(out, key=lambda r: (r["date"], r["code"]))


def parse_rss(xml: bytes, limit: int = 8) -> list[dict]:
    items = []
    for it in ET.fromstring(xml).iter("item"):
        title = (it.findtext("title") or "").strip()
        link = (it.findtext("link") or "").strip()
        src = (it.findtext("source") or "").strip()
        try:
            when = parsedate_to_datetime(it.findtext("pubDate") or "").astimezone(TPE)
        except (TypeError, ValueError):
            continue
        if src and title.endswith(" - " + src):
            title = title[: -len(src) - 3]
        items.append({"title": title, "link": link, "source": src,
                      "time": when.isoformat(timespec="minutes")})
    items.sort(key=lambda r: r["time"], reverse=True)
    return items[:limit]


def parse_vix_txt(text: str) -> dict[str, float]:
    """TAIFEX monthly file: 'YYYYMMDD<TAB>13450000<TAB>42.46<TAB>42.46' per trading day."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d{8})\s+\d+\s+([\d.]+)", line)
        if m:
            d = m.group(1)
            out[f"{d[:4]}-{d[4:6]}-{d[6:]}"] = float(m.group(2))
    return out


def parse_pc_ratio(page: str) -> dict[str, list[float]]:
    """TAIFEX TXO put/call page: date → [volume ratio %, open-interest ratio %]."""
    out = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.S):
        cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip()
                 for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)]
        if len(cells) >= 7 and re.fullmatch(r"\d{4}/\d{1,2}/\d{1,2}", cells[0]):
            y, m, d = (int(x) for x in cells[0].split("/"))
            vol, oi = num(cells[3]), num(cells[6])
            if vol is not None and oi is not None:
                out[f"{y:04d}-{m:02d}-{d:02d}"] = [vol, oi]
    return out


def parse_keep_trend(payload: dict) -> dict[str, float]:
    """TWSE dashboard BFIJ3U_TREND: whole-market account maintenance ratio (%), official."""
    if payload.get("stat") != "OK":
        return {}
    return {f"{r['date'][:4]}-{r['date'][4:6]}-{r['date'][6:]}": float(r["keepRate"])
            for r in payload.get("data", []) if r.get("keepRate") is not None}


def parse_fmtqik(payload: dict) -> dict[str, float]:
    """TWSE monthly market summary: date → total traded value (NT$)."""
    out = {}
    for t in _tables(payload):
        cd, cv = _col(t["fields"], "日期"), _col(t["fields"], "成交金額")
        if cd is None or cv is None:
            continue
        for row in t["data"]:
            d, v = roc_date(row[cd]), num(row[cv])
            if d and v:
                out[d] = v
    return out


def parse_ndc_signal(csv_text: str) -> list[list]:
    """NDC 景氣指標與燈號.csv → [[YYYY-MM, score, light], ...] (official monthly signal)."""
    lines = csv_text.lstrip("\ufeff").splitlines()
    head = [h.strip('"') for h in lines[0].split(",")]
    ci, cs, cl = head.index("Date"), head.index("景氣對策信號綜合分數"), head.index("景氣對策信號")
    out = []
    for line in lines[1:]:
        f = [x.strip('"') for x in line.split(",")]
        if len(f) <= max(ci, cs, cl) or not re.fullmatch(r"\d{6}", f[ci]):
            continue
        score = num(f[cs])
        if score is None:
            continue
        out.append([f"{f[ci][:4]}-{f[ci][4:]}", int(score), f[cl]])
    return out


def parse_t86(payload: dict) -> dict[str, list[float]]:
    """TWSE daily institutional trading by security (shares).

    code → [foreign buy, foreign sell, foreign net, trust buy, trust sell, trust net,
            dealer net, total net]; foreign excludes foreign dealers, as TWSE reports it.
    """
    if payload.get("stat") != "OK":
        return {}
    out = {}
    for t in _tables(payload):
        f = t["fields"]
        ci = _col(f, "證券代號")
        names = ("外陸資買進股數(不含外資自營商)", "外陸資賣出股數(不含外資自營商)",
                 "外陸資買賣超股數(不含外資自營商)", "投信買進股數", "投信賣出股數",
                 "投信買賣超股數", "自營商買賣超股數", "三大法人買賣超股數")
        # exact names: "自營商買賣超股數" is also a substring of "外資自營商買賣超股數"
        cols = [next((i for i, x in enumerate(f) if x.strip() == n), None) for n in names]
        if ci is None or any(c is None for c in cols):
            continue
        for row in t["data"]:
            vals = [num(row[c]) or 0.0 for c in cols]
            out[str(row[ci]).strip()] = vals
    return out


def merge_inst(prev: dict | None, date: str, rows: dict, keep: int = 10) -> dict:
    """Today's full rows, plus the last `keep` days of foreign / trust / dealer net per code."""
    prev = prev or {}
    dates = sorted(set(prev.get("dates", [])) | {date})[-keep:]
    old = {c: dict(zip(prev.get("dates", []), v, strict=False))
           for c, v in prev.get("hist", {}).items()}
    for c, r in rows.items():
        old.setdefault(c, {})[date] = [r[2], r[5], r[6]]
    hist = {c: [m.get(d) for d in dates] for c, m in old.items()
            if any(m.get(d) is not None for d in dates)}
    today = rows if date == dates[-1] else prev.get("today", {})
    return {"date": dates[-1], "today": today, "dates": dates, "hist": hist}


def merge_series(old: list | None, new: dict, keep: int = 750) -> list:
    """Date-keyed history kept as [[date, *values], ...]; new values replace old ones."""
    m = {r[0]: r[1:] for r in (old or [])}
    for d, v in new.items():
        m[d] = v if isinstance(v, list) else [v]
    return [[d, *m[d]] for d in sorted(m)][-keep:]


# -- history ------------------------------------------------------------------

def merge(prev: dict | None, day: dict, flows: dict | None) -> dict:
    """Add one trading day to the carried-forward history; re-adding a date replaces it."""
    prev = prev or {}
    old_dates = prev.get("dates", [])
    by_code = {c: dict(zip(old_dates, v, strict=False)) for c, v in prev.get("closes", {}).items()}
    for code, px in day["closes"].items():
        by_code.setdefault(code, {})[day["date"]] = px
    dates = sorted(set(old_dates) | {day["date"]})[-KEEP_DAYS:]
    closes = {}
    for code, m in by_code.items():
        row = [m.get(d) for d in dates]
        if any(x is not None for x in row):
            closes[code] = row
    index = dict(zip(prev.get("index_dates", []), prev.get("index", []), strict=False))
    index[day["date"]] = day["index"]
    idx_dates = sorted(index)[-KEEP_INDEX:]
    fl = {r["date"]: r for r in prev.get("flows", [])}
    if flows:
        fl[day["date"]] = {"date": day["date"], **flows}
    names = {**prev.get("names", {}), **day.get("names", {})}
    return {"dates": dates, "closes": closes, "names": {c: names.get(c, c) for c in closes},
            "index_dates": idx_dates, "index": [index[d] for d in idx_dates],
            "flows": [fl[d] for d in sorted(fl)][-60:]}


# -- main ---------------------------------------------------------------------

def fetch_day(d: dt.date) -> dict | None:
    s = d.strftime("%Y%m%d")
    return parse_mi_index(get_json(f"{TWSE}/afterTrading/MI_INDEX?date={s}&type=ALLBUT0999"
                                   "&response=json"))


def fetch_flows(d: dt.date) -> dict | None:
    s = d.strftime("%Y%m%d")
    return parse_bfi82u(get_json(f"{TWSE}/fund/BFI82U?type=day&dayDate={s}&response=json"))


def fetch_indicators(prev: dict | None, today: dt.date, log=print) -> dict:
    """Sentiment inputs, each from its official source. A failed source keeps its old history."""
    ind = dict((prev or {}).get("ind", {}))
    first = not ind

    def attempt(name, fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - one source down must not stop the update
            log(f"indicator {name} unavailable: {e}")

    def vix():
        months = {today.replace(day=1)}
        for k in range(1, 3 if not first else 6):
            months.add((today.replace(day=1) - dt.timedelta(days=28 * k)).replace(day=1))
        got = {}
        for mth in sorted(months):
            url = ("https://www.taifex.com.tw/file/taifex/Dailydownload/vix/log2data/"
                   f"{mth:%Y%m}new.txt")
            try:
                raw = get(url, retries=2)
            except Exception:  # noqa: BLE001 - next month's file may not exist yet
                continue
            got.update(parse_vix_txt(raw.decode("utf-8", "replace")))
        if got:
            ind["vix"] = merge_series(ind.get("vix"), got)

    def pcr():
        page = get("https://www.taifex.com.tw/cht/3/pcRatio").decode("utf-8", "replace")
        got = parse_pc_ratio(page)
        if got:
            ind["pcr"] = merge_series(ind.get("pcr"), got)

    def keep():
        got = parse_keep_trend(get_json(f"{TWSE}/marginTrading/BFIJ3U_TREND?response=json"))
        if got:
            ind["keep"] = merge_series(ind.get("keep"), got)

    def turnover():
        months = [today.replace(day=1)]
        if first:
            m = today.replace(day=1)
            for _ in range(12):
                m = (m - dt.timedelta(days=1)).replace(day=1)
                months.append(m)
        got = {}
        for mth in months:
            got.update(parse_fmtqik(get_json(f"{TWSE}/afterTrading/FMTQIK?date={mth:%Y%m}01"
                                              "&response=json")))
        if got:
            ind["turnover"] = merge_series(ind.get("turnover"), got)

    def signal():
        meta = json.loads(get("https://data.gov.tw/api/v2/rest/dataset/6099").decode("utf-8"))
        url = meta["result"]["distribution"][0]["resourceDownloadUrl"]
        z = zipfile.ZipFile(io.BytesIO(get(url)))
        rows = parse_ndc_signal(z.read("景氣指標與燈號.csv").decode("utf-8-sig"))
        if rows:
            ind["signal"] = rows[-36:]

    def inst():
        cur = (prev or {}).get("inst")
        have = set((cur or {}).get("dates", []))
        days = [d for d in (prev or {}).get("dates", [])][-10:] if not have else []
        days = sorted(set(days) | {today.isoformat()})
        for d in days:
            if d in have:
                continue
            rows = parse_t86(get_json(f"{TWSE}/fund/T86?date={d.replace('-', '')}"
                                      "&selectType=ALLBUT0999&response=json"))
            if rows:
                cur = merge_inst(cur, d, rows)
        if cur:
            ind["_inst"] = cur

    for name, fn in (("vix", vix), ("pcr", pcr), ("keep", keep), ("turnover", turnover),
                     ("signal", signal), ("inst", inst)):
        attempt(name, fn)
    return ind


def load_prev(src: str | None) -> dict | None:
    if not src:
        return None
    try:
        raw = get(src, retries=2) if src.startswith("http") else Path(src).read_bytes()
        return json.loads(raw.decode("utf-8"))
    except Exception as e:  # noqa: BLE001 - first run, or the site is down: rebuild
        print(f"no previous market.json ({e}); bootstrapping")
        return None


def build(prev: dict | None, today: dt.date, log=print) -> dict:
    have = set(prev.get("dates", [])) if prev else set()
    start = today - dt.timedelta(days=190 if not have else 10)  # 120 trading days on a first run
    hist = prev
    d = start
    while d <= today:
        if d.weekday() < 5 and d.isoformat() not in have:
            day = fetch_day(d)
            if day:
                hist = merge(hist, day, fetch_flows(d))
                log(f"{day['date']}: {len(day['closes'])} closes, TAIEX {day['index']:,.2f}")
        d += dt.timedelta(days=1)
    if not hist:
        raise SystemExit("no trading data fetched")
    try:
        exdiv = parse_twt48u(get_json(f"{TWSE}/exRight/TWT48U?response=json"))
    except Exception as e:  # noqa: BLE001 - keep the rest of the update
        log(f"ex-dividend schedule unavailable: {e}")
        exdiv = (prev or {}).get("exdiv", [])
    news = []
    for q in NEWS_QUERIES:
        url = ("https://news.google.com/rss/search?q=" + urllib.parse.quote(q + " when:2d")
               + "&hl=zh-TW&gl=TW&ceid=TW:zh-Hant")
        try:
            news += [dict(r, query=q) for r in parse_rss(get(url), limit=6)]
        except Exception as e:  # noqa: BLE001
            log(f"news '{q}' unavailable: {e}")
    seen, uniq = set(), []
    for r in sorted(news, key=lambda r: r["time"], reverse=True):
        if r["title"] not in seen:
            seen.add(r["title"])
            uniq.append(r)
    ind = fetch_indicators({**(prev or {}), "dates": hist["dates"]}, today, log)
    inst = ind.pop("_inst", (prev or {}).get("inst"))
    return {**hist, "ind": ind, "inst": inst,
            "exdiv": [r for r in exdiv if r["date"] >= today.isoformat()],
            "news": uniq[:20], "updated": dt.datetime.now(TPE).isoformat(timespec="minutes"),
            "source": "臺灣證券交易所 OpenData（政府資料開放授權條款）；新聞：Google News"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prev", help="URL or path of the previously published market.json")
    ap.add_argument("--out", default="site")
    ap.add_argument("--date", help="build as of this date (YYYY-MM-DD, default today in Taipei)")
    a = ap.parse_args()
    today = dt.date.fromisoformat(a.date) if a.date else dt.datetime.now(TPE).date()
    data = build(load_prev(a.prev), today)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "market.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")),
                                     encoding="utf-8")
    print(f"market.json: {len(data['dates'])} days to {data['dates'][-1]}, "
          f"{len(data['closes'])} securities, {len(data['exdiv'])} ex-dividend, "
          f"{len(data['news'])} news")
    print("latest flows:", data["flows"][-1] if data["flows"] else "none")
    print("next ex-dividend:", data["exdiv"][:3])
    if data.get("inst"):
        i = data["inst"]
        print(f"institutional by stock: {i['date']}, {len(i['today'])} codes, "
              f"{len(i['dates'])} days of history, 2881 → {i['today'].get('2881')}")
    for k, v in data.get("ind", {}).items():
        print(f"indicator {k}: {len(v)} rows, latest {v[-1] if v else None}")


if __name__ == "__main__":
    main()
