"""Intraday quotes for the phone app, from the TWSE market information system (MIS).

Runs on GitHub Actions about every 30 minutes while the market is open. It asks MIS
for every listed security (in batches), because the holdings live only on the phone
and the server must not know which ones they are. Output: quotes.json with, per
code, [last price, previous close], plus the TAIEX.

    python app/build_quotes.py --codes site/market.json --out site
"""

from __future__ import annotations

import argparse
import datetime as dt
import http.cookiejar
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

MIS = "https://mis.twse.com.tw/stock"
TPE = dt.timezone(dt.timedelta(hours=8))
BATCH = 50
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; twbt-app)",
           "Referer": "https://mis.twse.com.tw/stock/"}


def num(s) -> float | None:
    try:
        v = float(str(s).replace(",", ""))
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def last_price(row: dict) -> float | None:
    """Last trade ('z'); between trades MIS shows '-', so fall back to the best bid / ask."""
    p = num(row.get("z"))
    if p:
        return p
    bid = num(str(row.get("b", "")).split("_")[0])
    ask = num(str(row.get("a", "")).split("_")[0])
    if bid and ask:
        return round((bid + ask) / 2, 4)
    return bid or ask or num(row.get("o"))


def parse_mis(payload: dict) -> tuple[dict, str | None]:
    """getStockInfo.jsp → ({code: [last, prev_close]}, latest quote time 'HH:MM:SS')."""
    out, latest = {}, None
    for r in payload.get("msgArray", []):
        code, prev, last = r.get("c"), num(r.get("y")), last_price(r)
        if code and prev and last:
            out[code] = [last, prev]
            t = r.get("t")
            if t and (latest is None or t > latest):
                latest = t
    return out, latest


class Client:
    def __init__(self) -> None:
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        for page in ("/index.jsp", "/index", "/"):   # some MIS versions set a session cookie here
            try:
                self.get(MIS + page, retries=1)
                break
            except Exception:  # noqa: BLE001 - optional warm-up
                continue

    def get(self, url: str, retries: int = 3) -> bytes:
        for k in range(retries):
            try:
                req = urllib.request.Request(url, headers=HEADERS)
                with self.opener.open(req, timeout=30) as r:
                    return r.read()
            except Exception:  # noqa: BLE001 - retry, then give up on this batch
                if k == retries - 1:
                    raise
                time.sleep(3 * (k + 1))
        raise RuntimeError("unreachable")

    def quotes(self, channels: list[str]) -> dict:
        q = urllib.parse.quote("|".join(channels), safe="|_.")
        url = f"{MIS}/api/getStockInfo.jsp?ex_ch={q}&json=1&delay=0&_={int(time.time() * 1000)}"
        return json.loads(self.get(url).decode("utf-8"))


def build(codes: list[str], log=print) -> dict:
    c = Client()
    quotes, latest = {}, None
    index = None
    try:
        rows, t = parse_mis(c.quotes(["tse_t00.tw"]))     # TAIEX
        if rows:
            index = next(iter(rows.values()))
            latest = t
    except Exception as e:  # noqa: BLE001
        log(f"index quote unavailable: {e}")
    for i in range(0, len(codes), BATCH):
        chunk = [f"tse_{x}.tw" for x in codes[i:i + BATCH]]
        try:
            rows, t = parse_mis(c.quotes(chunk))
        except Exception as e:  # noqa: BLE001 - keep the other batches
            log(f"batch {i // BATCH}: {e}")
            continue
        quotes.update(rows)
        if t and (latest is None or t > latest):
            latest = t
        time.sleep(1.5)
    now = dt.datetime.now(TPE)
    return {"date": now.date().isoformat(), "time": latest or now.strftime("%H:%M:%S"),
            "fetched": now.isoformat(timespec="minutes"), "index": index, "q": quotes,
            "source": "臺灣證券交易所基本市況報導網站（盤中報價，可能有延遲）"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", required=True, help="market.json whose securities to quote")
    ap.add_argument("--out", default="site")
    a = ap.parse_args()
    m = json.loads(Path(a.codes).read_text(encoding="utf-8"))
    codes = sorted(m["closes"])
    data = build(codes)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "quotes.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")),
                                     encoding="utf-8")
    print(f"quotes.json: {data['date']} {data['time']}, {len(data['q'])} of {len(codes)} codes, "
          f"TAIEX {data['index']}, 2881 → {data['q'].get('2881')}")


if __name__ == "__main__":
    main()
