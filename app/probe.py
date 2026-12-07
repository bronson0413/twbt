"""Temporary: locate the data sources for the indicator cards."""
import io
import json
import re
import urllib.request
import zipfile

UA = {"User-Agent": "twbt-app-probe"}


def raw(u):
    req = urllib.request.Request(u, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def get(u):
    return raw(u).decode("utf-8", "replace")


def show(label, fn):
    try:
        print("==", label)
        print(fn()[:4000])
    except Exception as e:
        print("ERR", label, e)


def margin_js():
    js = get("https://www.twse.com.tw/dashboard/js/credit-margin.js")
    out = []
    for m in re.finditer(r"response=json", js):
        out.append(js[max(0, m.start() - 400): m.end() + 100].replace("\n", " "))
    return "\n---\n".join(out)


def ndc_zip():
    r = json.loads(get("https://data.gov.tw/api/v2/rest/dataset/6099"))["result"]
    url = r["distribution"][0]["resourceDownloadUrl"]
    z = zipfile.ZipFile(io.BytesIO(raw(url)))
    out = [str(z.namelist())]
    for n in z.namelist()[:3]:
        b = z.read(n)
        txt = b.decode("utf-8-sig", "replace")
        lines = txt.splitlines()
        out.append(f"{n}: {len(lines)} lines")
        out += lines[:2] + lines[-3:]
    return "\n".join(out)


show("margin js", margin_js)
show("ndc zip", ndc_zip)
