"""Temporary: print the shape of data sources the indicator page may use."""
import re
import urllib.request

UA = {"User-Agent": "twbt-app-probe"}


def get(u, data=None):
    req = urllib.request.Request(u, headers=UA, data=data)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8", "replace")


for u in ["https://www.taifex.com.tw/cht/7/vixDaily3MNew",
          "https://www.taifex.com.tw/cht/3/pcRatio"]:
    try:
        h = get(u)
        print("==", u, len(h))
        print("links:", sorted(set(re.findall(r'href="([^"]+)"', h)))[:400])
        for m in re.finditer(r"<table.*?</table>", h, re.S):
            t = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "|", m.group(0)))
            if re.search(r"\d{4}/\d{2}", t):
                print("table:", t[:1500])
        print("forms:", re.findall(r'<input[^>]+name="([^"]+)"[^>]*value="([^"]*)"', h)[:30])
    except Exception as e:
        print("ERR", u, e)
for u in ["https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN?date=20261204&selectType=MS&response=json",
          "https://www.twse.com.tw/rwd/zh/afterTrading/FMTQIK?date=20261101&response=json"]:
    try:
        print("==", u)
        print(get(u)[:1500])
    except Exception as e:
        print("ERR", u, e)
