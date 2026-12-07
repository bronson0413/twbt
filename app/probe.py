"""Temporary: locate the data sources for the indicator cards."""
import re
import urllib.request

UA = {"User-Agent": "twbt-app-probe"}


def get(u):
    req = urllib.request.Request(u, headers=UA)
    with urllib.request.urlopen(req, timeout=40) as r:
        b = r.read()
    for enc in ("utf-8", "big5", "cp950"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            pass
    return b.decode("utf-8", "replace")


def show(label, fn):
    try:
        print("==", label)
        print(fn()[:2500])
    except Exception as e:
        print("ERR", label, e)


show("vix txt", lambda: get("https://www.taifex.com.tw/file/taifex/Dailydownload/vix/log2data/202612new.txt"))
show("datagov 6099 links", lambda: "\n".join(sorted(set(
    re.findall(r'https?://[^"\'\s<>]+', get("https://data.gov.tw/dataset/6099")))))[:3000])
show("twse dashboard", lambda: "\n".join(sorted(set(
    re.findall(r'(?:src|href)="([^"]+)"', get("https://www.twse.com.tw/dashboard/zh/index.html"))))))
