"""Temporary: locate the data sources for the indicator cards."""
import json
import re
import urllib.request

UA = {"User-Agent": "twbt-app-probe"}


def get(u, data=None, headers=None):
    req = urllib.request.Request(u, headers={**UA, **(headers or {})}, data=data)
    with urllib.request.urlopen(req, timeout=40) as r:
        return r.read().decode("utf-8", "replace")


def show(label, fn):
    try:
        print("==", label)
        print(fn()[:3000])
    except Exception as e:
        print("ERR", label, e)


def vix_forms():
    h = get("https://www.taifex.com.tw/cht/7/vixDaily3MNew")
    out = re.findall(r"<form[^>]*>.*?</form>", h, re.S)
    snips = [re.sub(r"\s+", " ", f)[:600] for f in out if "下載" in f or "button7" in f]
    js = re.findall(r"[^\n]*(?:getVix|vixDaily|download|Download)[^\n]*", h)
    return "\n".join(snips[:6]) + "\nJS:\n" + "\n".join(j.strip()[:300] for j in js[:20])


def twse_dash():
    h = get("https://www.twse.com.tw/zh/index.html")
    return "\n".join(sorted(set(re.findall(r'href="([^"]*(?:dashboard|Dashboard|儀表)[^"]*)"', h))))


def ndc_json():
    return get("https://index.ndc.gov.tw/n/json/data/eco/indicators", data=b"",
               headers={"Content-Type": "application/json"})


def datagov():
    raw = get("https://data.gov.tw/api/v2/rest/dataset?q=%E6%99%AF%E6%B0%A3%E6%8C%87%E6%A8%99%E5%8F%8A%E7%87%88%E8%99%9F")
    return raw


show("vix forms", vix_forms)
show("twse dashboard links", twse_dash)
show("ndc json", ndc_json)
show("data.gov.tw search", datagov)
show("ndc index page", lambda: "\n".join(sorted(set(re.findall(r'(?:src|href)="([^"]+)"', get("https://index.ndc.gov.tw/n/zh_tw"))))))
