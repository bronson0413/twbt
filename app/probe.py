"""Temporary: locate the data sources for the indicator cards."""
import io
import json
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
        print(fn()[:3500])
    except Exception as e:
        print("ERR", label, e)


B = "https://www.twse.com.tw/rwd/zh/marginTrading/"
show("BFIJ3U", lambda: get(B + "BFIJ3U?response=json"))
show("BFIJ3U_TREND", lambda: get(B + "BFIJ3U_TREND?response=json"))
show("MI_MARGN_TREND", lambda: get(B + "MI_MARGN_TREND?response=json")[:1500])


def ndc():
    r = json.loads(get("https://data.gov.tw/api/v2/rest/dataset/6099"))["result"]
    z = zipfile.ZipFile(io.BytesIO(raw(r["distribution"][0]["resourceDownloadUrl"])))
    lines = z.read("景氣指標與燈號.csv").decode("utf-8-sig").splitlines()
    return "\n".join(lines[:2] + lines[-4:])


show("ndc signal csv", ndc)
