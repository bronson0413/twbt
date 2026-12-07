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
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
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
    return {**hist, "exdiv": [r for r in exdiv if r["date"] >= today.isoformat()],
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


if __name__ == "__main__":
    main()
