"""market.json builder for the phone app: TWSE payload parsing and history merging."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "build_market", Path(__file__).resolve().parents[1] / "app" / "build_market.py")
bm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm)

MI = {
    "stat": "OK", "date": "20261204",
    "tables": [
        {"title": "115年12月04日 價格指數(臺灣證券交易所)",
         "fields": ["指數", "收盤指數", "漲跌(+/-)", "漲跌點數", "漲跌百分比(%)", "特殊處理註記"],
         "data": [["寶島股價指數", "30,000.00", "<p style= color:red>+</p>", "1.00", "0.01", ""],
                  ["發行量加權股價指數", "27,123.45", "<p style= color:green>-</p>", "300.00",
                   "-1.09", ""]]},
        {"title": "每日收盤行情(全部(不含權證、牛熊證))",
         "fields": ["證券代號", "證券名稱", "成交股數", "成交筆數", "成交金額", "開盤價", "最高價",
                    "最低價", "收盤價", "漲跌(+/-)", "漲跌價差"],
         "data": [["0050", "元大台灣50", "1", "1", "1", "92", "93", "91", "91.65",
                   "<p style= color:green>-</p>", "4.75"],
                  ["2330", "台積電", "1", "1", "1", "1,500", "1,510", "1,480", "1,490.00",
                   "<p style= color:green>-</p>", "20.00"],
                  ["9999", "停牌股", "0", "0", "0", "--", "--", "--", "--", " ", "0.00"]]},
    ],
}


def test_parse_mi_index_current_and_old_layout():
    d = bm.parse_mi_index(MI)
    assert d["date"] == "2026-12-04" and d["index"] == pytest.approx(27123.45)
    assert d["closes"] == {"0050": 91.65, "2330": 1490.0} and d["names"]["0050"] == "元大台灣50"
    old = {"stat": "OK", "date": "20261204"}
    for k, t in enumerate(MI["tables"], start=1):
        old[f"fields{k}"], old[f"data{k}"] = t["fields"], t["data"]
    assert bm.parse_mi_index(old)["closes"] == d["closes"]
    assert bm.parse_mi_index({"stat": "很抱歉，沒有符合條件的資料!"}) is None


def test_parse_flows_exdiv_and_rss():
    f = bm.parse_bfi82u({"stat": "OK", "fields": ["單位名稱", "買進金額", "賣出金額", "買賣差額"],
                         "data": [["自營商(自行買賣)", "1", "1", "-100"],
                                  ["自營商(避險)", "1", "1", "50"],
                                  ["投信", "1", "1", "2,000"],
                                  ["外資及陸資(不含外資自營商)", "1", "1", "-30,000"],
                                  ["外資自營商", "1", "1", "10"],
                                  ["合計", "1", "1", "-28,040"]]})
    assert f == {"foreign": -29990.0, "trust": 2000.0, "dealer": -50.0, "total": -28040.0}
    ex = bm.parse_twt48u({"stat": "OK", "fields": ["除權除息日期", "股票代號", "名稱", "除權息",
                                                    "無償配股率", "現金股利"],
                          "data": [["115年12月18日", "2881", "富邦金", "息", "0", "3.5"],
                                   ["115年12月10日", "00923", "群益台ESG低碳50", "息", "0",
                                    "0.9"]]})
    assert [r["date"] for r in ex] == ["2026-12-10", "2026-12-18"] and ex[1]["cash"] == 3.5
    rss = b"""<rss><channel>
      <item><title>Market falls - CNA</title><link>https://x/1</link><source>CNA</source>
        <pubDate>Fri, 04 Dec 2026 07:00:00 GMT</pubDate></item>
      <item><title>Old</title><link>https://x/2</link><pubDate>Thu, 03 Dec 2026 07:00:00 GMT
      </pubDate></item></channel></rss>"""
    items = bm.parse_rss(rss)
    assert items[0] == {"title": "Market falls", "link": "https://x/1", "source": "CNA",
                        "time": "2026-12-04T15:00+08:00"}


def test_merge_aligns_by_date_and_is_idempotent():
    d1 = {"date": "2026-12-03", "index": 1.0, "closes": {"A": 10.0, "B": 20.0}, "names": {}}
    d2 = {"date": "2026-12-04", "index": 2.0, "closes": {"A": 11.0, "C": 5.0}, "names": {}}
    h = bm.merge(bm.merge(None, d1, None), d2, {"foreign": 1, "trust": 0, "dealer": 0,
                                                 "total": 1})
    assert h["dates"] == ["2026-12-03", "2026-12-04"]
    assert h["closes"] == {"A": [10.0, 11.0], "B": [20.0, None], "C": [None, 5.0]}
    again = bm.merge(h, dict(d2, closes={"A": 12.0, "C": 5.0}), None)
    assert again["dates"] == h["dates"] and again["closes"]["A"] == [10.0, 12.0]
    assert again["index"] == [1.0, 2.0] and len(again["flows"]) == 1


def test_indicator_parsers():
    vix = bm.parse_vix_txt("交易日期\t時間\t指數\t平均\n--------\n"
                           "20261201\t13450000\t\t\t42.46\t\t42.46\n"
                           "20261204\t13450000\t\t\t42.77\t\t42.76\n")
    assert vix == {"2026-12-01": 42.46, "2026-12-04": 42.77}
    page = """<table><tr><th>日期</th><th>賣權成交量</th><th>買權成交量</th>
      <th>買賣權成交量比率%</th><th>賣權未平倉量</th><th>買權未平倉量</th><th>買賣權未平倉量比率%</th></tr>
      <tr><td>2026/12/7</td><td>118,282</td><td>148,921</td><td>79.43</td><td> 68,712</td>
      <td> 125,246</td><td>54.86</td></tr></table>"""
    assert bm.parse_pc_ratio(page) == {"2026-12-07": [79.43, 54.86]}
    keep = bm.parse_keep_trend({"stat": "OK", "data": [{"date": "20261204", "keepRate": 181.64}]})
    assert keep == {"2026-12-04": 181.64}
    fm = bm.parse_fmtqik({"stat": "OK", "fields": ["日期", "成交股數", "成交金額", "成交筆數",
                                                    "發行量加權股價指數", "漲跌點數"],
                          "data": [["115/11/02", "1", "799,687,507,911", "1", "44,920.14", "-1"]]})
    assert fm == {"2026-11-02": 799687507911.0}
    csv = ('"Date","領先指標綜合指數","景氣對策信號綜合分數","景氣對策信號"\n'
           "198201,12.3,-,-\n202609,144.8,41,紅\n202610,147.7,40,紅\n")
    assert bm.parse_ndc_signal(csv) == [["2026-09", 41, "紅"], ["2026-10", 40, "紅"]]
    hist = bm.merge_series([["2026-12-01", 1.0]], {"2026-12-01": 2.0, "2026-12-02": [3.0, 4.0]})
    assert hist == [["2026-12-01", 2.0], ["2026-12-02", 3.0, 4.0]]


def test_t86_uses_exact_columns_and_history_rolls():
    fields = ["證券代號", "證券名稱", "外陸資買進股數(不含外資自營商)",
              "外陸資賣出股數(不含外資自營商)", "外陸資買賣超股數(不含外資自營商)",
              "外資自營商買進股數", "外資自營商賣出股數",
              "外資自營商買賣超股數", "投信買進股數", "投信賣出股數", "投信買賣超股數",
              "自營商買賣超股數", "自營商買進股數(自行買賣)", "三大法人買賣超股數"]
    row = ["2881", "富邦金", "3,000", "5,000", "-2,000", "9", "9", "999", "100", "0", "100",
           "-50", "1", "-1,950"]
    rows = bm.parse_t86({"stat": "OK", "fields": fields, "data": [row]})
    assert rows["2881"] == [3000, 5000, -2000, 100, 0, 100, -50, -1950]
    h = None
    for k in range(12):
        h = bm.merge_inst(h, f"2026-11-{10 + k:02d}", {"2881": [0, 0, k, 0, 0, 0, 0, k]})
    assert len(h["dates"]) == 10 and h["hist"]["2881"][-1] == [11, 0, 0]
    assert h["today"]["2881"][2] == 11


def test_mis_quotes_parse_last_trade_or_quote():
    spec_q = importlib.util.spec_from_file_location(
        "build_quotes", Path(__file__).resolve().parents[1] / "app" / "build_quotes.py")
    bq = importlib.util.module_from_spec(spec_q)
    spec_q.loader.exec_module(bq)
    payload = {"msgArray": [
        {"c": "2881", "z": "126.5000", "y": "125.5000", "t": "11:05:00"},
        {"c": "0050", "z": "-", "y": "91.6500", "b": "92.0000_91.9500_", "a": "92.1000_92.1500_",
         "t": "11:05:05"},
        {"c": "9999", "z": "-", "y": "10.00"},                 # no trade, no quote: skipped
    ]}
    rows, latest = bq.parse_mis(payload)
    assert rows == {"2881": [126.5, 125.5], "0050": [92.05, 91.65]} and latest == "11:05:05"
