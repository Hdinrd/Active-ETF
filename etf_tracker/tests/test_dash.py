# -*- coding: utf-8 -*-
"""看盤系統「主動 ETF」區塊的離線測試。"""
import numpy as np
import pandas as pd
import pytest

from etf_tracker import config, core, dash, market, store


def _h(etf, date, rows):
    return [dict(etf=etf, date=date, code=c, name=c, weight=w, shares=float(s), unit="股") for c, w, s in rows]


def _frame(rows):
    return store.add_asset_type(pd.DataFrame(rows))


BASE = [("2330", 10.0, 1_000_000), ("2454", 8.0, 200_000), ("2317", 6.0, 900_000), ("2308", 5.0, 300_000), ("3017", 4.0, 150_000)]


def _split_case(factor=2.98279):
    """三檔 ETF 都持有 6669；1/5 配股，股數同時乘上 factor（捨去小數），權重不變。"""
    rows = []
    for etf, s in (("A", 15_000), ("B", 221_000), ("C", 700_001)):
        rows += _h(etf, "2026-01-02", BASE + [("6669", 4.0, s)])
        rows += _h(etf, "2026-01-05", BASE + [("6669", 4.0, int(s * factor))])
    return _frame(rows)


def test_stock_dividend_is_not_a_buy():
    h = _split_case()
    ev = core.share_events(h, core.build_pairs(h, core.trading_calendar(h)))
    assert list(ev["code"]) == ["6669"] and ev["factor"].iloc[0] == pytest.approx(2.98279, rel=1e-3)
    ch, _ = core.compute_changes(h)
    x = ch[ch["code"] == "6669"]
    assert len(x) == 3 and not x["action"].isin(core.BUY_ACTIONS + core.SELL_ACTIONS).any()


def test_real_buys_are_not_treated_as_share_events():
    """三檔都買，但倍數不一樣：是買進，不是股本變動。"""
    rows = []
    for etf, s, k in (("A", 15_000, 2.0), ("B", 221_000, 1.5), ("C", 700_001, 1.2)):
        rows += _h(etf, "2026-01-02", BASE + [("6669", 4.0, s)])
        rows += _h(etf, "2026-01-05", BASE + [("6669", 4.0 * k, int(s * k))])
    h = _frame(rows)
    assert core.share_events(h, core.build_pairs(h, core.trading_calendar(h))).empty
    ch, _ = core.compute_changes(h)
    assert (ch[ch["code"] == "6669"]["action"] == "add").all()


def test_size_is_aligned_to_previous_day():
    """pocket.tw 第 t 天公布的是 t-1 天的規模：價格跌、沒有申贖時，單位數變化要是 0。"""
    d = pd.DataFrame({"etf": "A", "name": "A", "date": ["2026-01-02", "2026-01-05", "2026-01-06"], "close": [10.0, 9.0, 9.9],
                      "volume": 1, "aum_100m": [111.0, 100.0, 90.0], "inception": "2025-01-01"})     # 真正規模：1/2=100、1/5=90
    a = core.aum_lookup(d).set_index("date")
    assert a.at["2026-01-02", "units"] == pytest.approx(a.at["2026-01-05", "units"])
    assert np.isnan(a.at["2026-01-06", "units"])


def _changes(seq):
    """seq: [(date, action, w_prev)]，單一 ETF、單一個股。"""
    ds = [d for d, *_ in seq]
    return pd.DataFrame({"etf": "A", "code": "9999", "asset": "tw_stock", "valid": True, "date": ds, "prev_date": [None] + ds[:-1],
                         "action": [a for _, a, _ in seq], "w_prev": [w for *_, w in seq], "w_cur": 0.0})


def test_build_events_start_extend_and_stop():
    d = [f"2026-01-{i:02d}" for i in range(5, 15)]
    e = dash.build_events(_changes([(d[0], "none", 0.0), (d[1], "new", 0.0), (d[2], "none", 0.3), (d[3], "add", 0.3), (d[4], "none", 0.6), (d[5], "none", 0.6), (d[6], "none", 0.6), (d[7], "add", 0.6)]))
    assert len(e) == 1                                             # 權重已經超過 0.25% 的加碼不算新的建倉
    assert (e["date"].iloc[0], e["buy_days"].iloc[0], e["last_buy"].iloc[0], e["end"].iloc[0]) == (d[1], 2, d[3], "idle")
    assert dash.build_events(_changes([(d[0], "none", 0.0), (d[1], "new", 0.0), (d[2], "trim", 0.2)]))["end"].iloc[0] == "sell"
    assert dash.build_events(_changes([(d[0], "none", 0.0), (d[1], "new", 0.0), (d[2], "none", 0.2)]))["end"].iloc[0] == "open"


def test_inventory_cost_is_moving_average():
    days = ["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"]
    s = pd.DataFrame({"etf": "A", "date": days, "code": "2330", "name": "x", "weight": 1.0, "adj": [100.0, 200.0, 50.0, 100.0]})
    v = pd.DataFrame({"2330": [10.0, 20.0, 99.0, 25.0]}, index=days)
    c = dash.inventory_cost(s, v).set_index("date")["cost"]
    assert c.tolist() == pytest.approx([10.0, 15.0, 15.0, 20.0])   # 買進加權、賣出不改、再買進加權


def test_old_prices_and_shares_move_to_current_basis():
    ev = pd.DataFrame({"date": ["2026-01-05"], "code": ["6669"], "factor": [3.0]})
    h = _frame(_h("A", "2026-01-02", [("6669", 4.0, 1000)]) + _h("A", "2026-01-05", [("6669", 4.0, 3000)]))
    assert dash.to_current_basis(h, ev)["adj"].tolist() == [3000.0, 3000.0]


def test_ledger_is_append_only(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    ev = pd.DataFrame({"etf": ["A"], "code": ["2330"], "date": ["2026-12-24"]})
    dash.log_builds(ev, "2026-12-24", {"2330": "台積電"}, "t1")
    ev2 = pd.DataFrame({"etf": ["A", "B", "B"], "code": ["2330", "2330", "2317"], "date": ["2026-12-24", "2026-12-24", "2026-12-24"]})
    led = dash.log_builds(ev2, "2026-12-24", {}, "t2").set_index("code")
    assert led.at["2330", "etfs"] == "A" and led.at["2330", "logged_at"] == "t1"      # 已經記下的不改
    assert led.at["2317", "logged_at"] == "t2" and len(led) == 2
    dash.log_regime("2026-12-24,空頭,弱勢整理")
    assert dash.log_regime("2026-12-24,多頭,大多頭")["trend"].tolist() == ["空頭"]
    assert len(dash.log_regime("")) == 1


def test_ledger_scoring_uses_next_close_and_total_return():
    cal = [f"d{i:03d}" for i in range(30)]
    led = pd.DataFrame([{"date": "d000", "code": "X", "name": "x", "etfs": "A", "logged_at": ""}, {"date": "d029", "code": "X", "name": "x", "etfs": "A", "logged_at": ""}])
    close = pd.DataFrame({"X": np.linspace(100, 129, 30)}, index=cal)
    tri = pd.Series(np.linspace(1000, 1000, 30), index=cal)
    a, b = dash.score_ledger(led, close, tri, pd.DataFrame({"date": ["d000"], "trend": ["多頭"], "scene": ["大多頭"]}))
    assert (a["entry_date"], a["entry"], a["days"], a["state"], a["trend"]) == ("d001", 101.0, 20, "已計分", "多頭")
    assert a["ret"] == pytest.approx((121 / 101 - 1) * 100, abs=0.01) and a["ex"] == a["ret"]
    assert b["state"] == "等隔天收盤" and b["ret"] is None


def test_builds_known_too_late_are_not_scored():
    cal = [f"2027-01-{i:02d}" for i in range(4, 30)]
    led = pd.DataFrame([{"date": cal[0], "code": "X", "name": "x", "etfs": "A", "logged_at": f"{cal[1]} {hm}"} for hm in ("07:30", "20:10")])
    close, tri = pd.DataFrame({"X": np.arange(100.0, 126.0)}, index=cal), pd.Series(1000.0, index=cal)
    a, b = dash.score_ledger(led, close, tri, pd.DataFrame(columns=["date", "trend", "scene"]))
    assert a["state"] == "已計分" and (b["state"], b["ret"]) == ("太晚，不計分", None)


@pytest.mark.parametrize("trend,scene,want", [("多頭", "大多頭", True), ("多頭", "小多頭", True), ("多頭", "多頭警訊", False), ("修正", "弱勢整理", False), ("空頭", "空頭恐慌", False), ("", "", None)])
def test_switch_rule(trend, scene, want):
    assert dash.gate(trend, scene) is want


def test_push_lines():
    d0, d1, d2 = "2027-01-04", "2027-01-05", "2027-01-06"
    m = {"asof": d1, "n_ok": 28, "n_tw": 28, "late": "", "trust_ok": True, "trust_cov": 100.0, "market_asof": d1, "n_builds": 2, "n_multi": 1, "generated_at": "g"}
    builds = [{"code": "2049", "name": "上銀", "n": 3, "gap": -1.25}, {"code": "3533", "name": "嘉澤", "n": 1, "gap": 2.0}]
    new = pd.DataFrame({"etf": ["A", "B"], "code": ["3533", "2049"], "date": [d1, d1]})
    reg = pd.DataFrame({"date": [d0, d1], "trend": ["修正", "多頭"], "scene": ["弱勢整理", "小多頭"]})
    names = {"2049": "上銀", "3533": "嘉澤"}
    b = dash.brief(m, builds, new, names, [], reg, [d0, d1])
    assert b["ok"] is True and b["lines"] == [
        "【跟單開關打開】主動 ETF 1/5（28/28 檔到齊）｜跟單開關 開（多頭・小多頭）｜建倉中 2 檔，1 檔有 2 家以上",
        "今天開始建倉：上銀（B 加入，共 3 家）、嘉澤（A）", "多家一起建倉：上銀 3 家（離均價 −1.2%）"]
    b = dash.brief(m | {"asof": d2, "late": "C", "trust_ok": False}, [], new.iloc[:0], names, [], reg, [d0, d1])
    assert b["ok"] is False and b["lines"][1:] == ["今天沒有新的建倉", "⚠ 持股還沒更新：C；投信買賣超未到齊；官方行情只到 1/5"] and "標籤未到" in b["lines"][0]
    cal = [f"d{i:03d}" for i in range(25)]
    led = [{"state": "已計分", "entry_date": "d004", "ret": 3.0, "ex": 1.0}, {"state": "已計分", "entry_date": "d001", "ret": 0.0, "ex": -2.0}]
    assert dash.brief(m, [], new.iloc[:0], names, led, reg, cal)["lines"][-1] == "名單到期計分 1 筆：平均 +3.0%，比大盤 +1.0%；上線後累計 2 筆，比大盤 −0.5%"


def test_official_quotes_and_trust(monkeypatch, tmp_path):
    group = ["買進股數", "賣出股數", "買賣超股數"]
    fake = {
        "MI_INDEX": {"stat": "OK", "tables": [
            {"fields": ["指數", "收盤指數"], "data": [["發行量加權股價指數", "37,271.13"]]},
            {"fields": ["報酬指數", "收盤指數"], "data": [["發行量加權股價報酬指數", "86,319.12"]]},
            {"fields": ["證券代號", "證券名稱", "成交股數", "成交筆數", "成交金額", "開盤價", "最高價", "最低價", "收盤價"], "data": [["2379", "瑞昱", "2,000", "1", "1,700,000", "1", "1", "1", "856.00"], ["2330", "台積電", "--", "0", "0", "--", "--", "--", "--"]]}]},
        "T86": {"stat": "OK", "fields": ["證券代號", "證券名稱", "投信買賣超股數"], "data": [["2379", "瑞昱", "-1,234"]]},
        "otc": {"tables": [{"fields": ["代號", "名稱", "收盤 ", "成交股數  ", " 成交金額(元)"], "data": [["6223", "旺矽", "2,970.00", "1,000", "2,990,000"]]}]},
        "dailyTrade": {"tables": [{"fields": ["代號", "名稱"] + group * 7 + ["三大法人買賣超股數合計"], "data": [["6223", "旺矽"] + [str(i) for i in range(21)] + ["0"]]}]},
    }
    monkeypatch.setattr(market, "_get", lambda url, **k: fake[url.rsplit("/", 1)[1]])
    q = market.one_day("2026-12-23", {"2379", "2330", "6223"}).set_index("code")
    assert q.at["2379", "vwap"] == 850.0 and q.at["2379", "trust"] == -1234
    assert q.at["6223", "close"] == 2970.0 and q.at["6223", "trust"] == 11       # 投信是第 4 組的買賣超
    assert q.at["2330", "trust"] == 0 and np.isnan(q.at["2330", "close"])
    assert q.at["TAIEX", "close"] == 37271.13 and q.at["TRI", "close"] == 86319.12


def test_market_update_is_newest_first_and_stops_on_budget(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(store, "load_holdings", lambda: _frame(_h("A", "2026-12-23", BASE)))
    clock = iter(range(0, 10_000, 100))                            # 每看一次時鐘過 100 秒
    monkeypatch.setattr(market.time, "monotonic", lambda: next(clock))
    seen = []

    def fake(d, codes):
        seen.append(d)
        if d == "2026-12-22":
            raise market.NotYet("休市")
        return pd.DataFrame([[d, "2330", "台積電", 1.0, 1.0, 1.0, 1.0, 0.0]], columns=market.COLS)

    monkeypatch.setattr(market, "one_day", fake)
    done = market.update(5, until="2026-12-23", minutes=5)
    assert seen == ["2026-12-23", "2026-12-22", "2026-12-21"] and done == ["2026-12-23", "2026-12-21"]
    assert sorted(market.read()["date"]) == ["2026-12-21", "2026-12-23"]


def test_day_without_otc_quotes_is_not_complete():
    def day(d, n, trust=0.0):
        return [dict(date=d, code=f"{i:04d}", trust=trust) for i in range(n)] + [dict(date=d, code=c, trust=np.nan) for c in ("TAIEX", "TRI")]
    m = pd.DataFrame(day("2026-12-07", 469) + day("2026-12-08", 363) + day("2026-12-24", 470, np.nan))
    assert [market.complete(m, d) for d in ("2026-12-07", "2026-12-08", "2026-12-24")] == [True, False, False]


def test_empty_otc_answer_is_asked_again(monkeypatch):
    monkeypatch.setattr(market.time, "sleep", lambda s: None)
    left = [market.NotYet("空的"), market.NotYet("空的"), "有了"]

    def fn(d):
        x = left.pop(0)
        if isinstance(x, Exception):
            raise x
        return x
    assert market.again(fn, "2026-12-23") == "有了"
    with pytest.raises(market.NotYet):
        market.again(lambda d: (_ for _ in ()).throw(market.NotYet("空的")), "2026-12-23")
