"""Temporary: locate the data sources for the indicator cards."""
import json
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
        print(fn()[:4000])
    except Exception as e:
        print("ERR", label, e)


def dist():
    r = json.loads(get("https://data.gov.tw/api/v2/rest/dataset/6099"))["result"]
    return json.dumps(r.get("distribution"), ensure_ascii=False, indent=0)


def margin_page():
    base = "https://www.twse.com.tw/dashboard/zh/credit/"
    h = get(base + "margin.html")
    out = ["scripts: " + " ".join(re.findall(r'<script[^>]+src="([^"]+)"', h))]
    out += sorted(set(re.findall(r'["\']([^"\']*(?:json|api|rwd|\.csv)[^"\']*)["\']', h)))[:40]
    for s in re.findall(r'<script[^>]+src="([^"]+)"', h)[:8]:
        u = s if s.startswith("http") else (
            "https://www.twse.com.tw" + s if s.startswith("/") else base + s)
        try:
            js = get(u)
            hits = sorted(set(re.findall(
                r'["\'`]([^"\'`\s]*(?:json|/api/|rwd/|dashboard/)[^"\'`\s]*)["\'`]', js)))
            out.append(f"{u}: {hits[:30]}")
        except Exception as e:
            out.append(f"ERR {u} {e}")
    return "\n".join(out)


show("datagov distribution", dist)
show("dashboard margin", margin_page)
