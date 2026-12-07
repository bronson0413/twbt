"""Temporary: locate the data sources for the indicator cards."""
import re
import urllib.request

UA = {"User-Agent": "twbt-app-probe"}


def get(u):
    req = urllib.request.Request(u, headers=UA)
    with urllib.request.urlopen(req, timeout=40) as r:
        return r.read().decode("utf-8", "replace")


def show(label, fn):
    try:
        print("==", label)
        print(fn()[:3000])
    except Exception as e:
        print("ERR", label, e)


show("datagov api 6099", lambda: get("https://data.gov.tw/api/v2/rest/dataset/6099"))
show("twse dashboard raw", lambda: get("https://www.twse.com.tw/dashboard/zh/index.html"))


def dash_js():
    h = get("https://www.twse.com.tw/dashboard/zh/index.html")
    out = []
    for s in re.findall(r'<script[^>]+src="([^"]+)"', h)[:6]:
        u = s if s.startswith("http") else "https://www.twse.com.tw" + (s if s.startswith("/") else "/dashboard/zh/" + s)
        try:
            js = get(u)
            out += sorted(set(re.findall(r'["\'](/[A-Za-z0-9_/\-]*(?:api|rwd|dashboard)[A-Za-z0-9_/\-\.\?=&]*)["\']', js)))
        except Exception as e:
            out.append(f"ERR {u} {e}")
    return "\n".join(out)


show("dashboard js endpoints", dash_js)
