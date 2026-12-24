# -*- coding: utf-8 -*-
"""
每日行情與投信買賣超（證交所、櫃買中心官方資料，不用 token）。

  python -m etf_tracker.market              # 補最近 5 個交易日裡還沒到齊的
  python -m etf_tracker.market --days 60    # 回補最近 60 個交易日（從新到舊，超過 40 分鐘就停，再跑一次會接著補）

存成 data/market/YYYY-MM.csv（一列一檔一天），只留曾出現在主動式 ETF 持股裡的台股，另外兩列：
  TAIEX   加權指數收盤
  TRI     加權股價報酬指數（含息），算「比大盤」用
欄位：date, code, name, close, vwap, volume(股), value(元), trust(投信買賣超股數)
vwap = 成交金額 / 成交股數，就是當日均價。
"""
from __future__ import annotations

import argparse
import re
import sys
import time

import numpy as np
import pandas as pd

from . import config, store

TWSE = "https://www.twse.com.tw/rwd/zh/"
TPEX = "https://www.tpex.org.tw/www/zh-tw/"
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
           "Accept": "application/json, text/plain, */*", "Accept-Language": "zh-TW,zh;q=0.9"}
GAP = {"www.twse.com.tw": 3.2, "www.tpex.org.tw": 1.5}     # 同一個網站兩次請求的間隔（秒）；證交所限制每 5 秒 3 次
COLS = ["date", "code", "name", "close", "vwap", "volume", "value", "trust"]
_last: dict[str, float] = {}


class NotYet(RuntimeError):
    """那一天還沒公布或休市。"""


def market_dir():
    return config.DATA_DIR / "market"


def num(x) -> float:
    s = re.sub(r"<[^>]*>|[,\s+]", "", str(x))
    try:
        return float(s)
    except ValueError:
        return np.nan


def _get(url: str, **params) -> dict:
    import requests
    host, err = url.split("/")[2], None
    for i in range(3):
        w = GAP.get(host, 2.0) - (time.monotonic() - _last.get(host, -99.0))
        if w > 0:
            time.sleep(w)
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            _last[host] = time.monotonic()
            return r.json()
        except Exception as e:  # noqa: BLE001  被限流時回的是 HTML
            _last[host] = time.monotonic()
            err = e
            if i < 2:
                time.sleep(12 * (i + 1))
    raise RuntimeError(f"{url} {params}: {err}")


def _clean(s) -> str:
    return re.sub(r"\s|<[^>]*>", "", str(s))


def _table(tables, *need):
    """找出欄位名稱同時含 need 的那張表，回傳 (欄名清單, 資料列)。"""
    for t in tables or []:
        f = [_clean(c) for c in (t.get("fields") or [])]
        if all(any(n in c for c in f) for n in need):
            return f, t.get("data") or []
    return None, []


def _ix(fields, *names) -> int:
    for n in names:
        for i, c in enumerate(fields):
            if c == n or c.startswith(n):
                return i
    raise KeyError(names)


# ---------------------------------------------------------------------------
# 上市
# ---------------------------------------------------------------------------
def twse_quotes(d: str) -> tuple[pd.DataFrame, dict]:
    j = _get(TWSE + "afterTrading/MI_INDEX", date=d.replace("-", ""), type="ALLBUT0999", response="json")
    if j.get("stat") != "OK":
        raise NotYet(f"MI_INDEX {d}: {j.get('stat')}")
    f, rows = _table(j.get("tables"), "證券代號", "收盤價")
    if not rows:
        raise NotYet(f"MI_INDEX {d}: 沒有個股行情")
    c, n, v, a, p = (_ix(f, x) for x in ("證券代號", "證券名稱", "成交股數", "成交金額", "收盤價"))
    q = pd.DataFrame([(_clean(r[c]), _clean(r[n]), num(r[p]), num(r[v]), num(r[a])) for r in rows], columns=["code", "name", "close", "volume", "value"])
    idx = {}
    for t in j.get("tables") or []:
        for r in t.get("data") or []:
            k = _clean(r[0]) if r else ""
            if k == "發行量加權股價指數":
                idx["TAIEX"] = num(r[1])
            elif k == "發行量加權股價報酬指數":
                idx["TRI"] = num(r[1])
    return q, idx


def twse_trust(d: str) -> pd.DataFrame:
    j = _get(TWSE + "fund/T86", date=d.replace("-", ""), selectType="ALLBUT0999", response="json")
    if j.get("stat") != "OK":
        raise NotYet(f"T86 {d}: {j.get('stat')}")
    f = [_clean(x) for x in j["fields"]]
    c, t = _ix(f, "證券代號"), _ix(f, "投信買賣超股數")
    return pd.DataFrame([(_clean(r[c]), num(r[t])) for r in j["data"]], columns=["code", "trust"])


# ---------------------------------------------------------------------------
# 上櫃
# ---------------------------------------------------------------------------
def tpex_quotes(d: str) -> pd.DataFrame:
    err = None
    for path, extra in (("afterTrading/otc", {"type": "EW"}), ("afterTrading/dailyQuotes", {})):       # 後者含權證，檔案大十幾倍，只當備援
        try:
            j = _get(TPEX + path, date=d.replace("-", "/"), id="", response="json", **extra)
            f, rows = _table(j.get("tables"), "代號", "收盤", "成交股數")
            if not rows:
                raise NotYet(f"{path} {d}: 沒有資料")
            c, n, p, v, a = _ix(f, "代號"), _ix(f, "名稱"), _ix(f, "收盤"), _ix(f, "成交股數"), _ix(f, "成交金額")
            return pd.DataFrame([(_clean(r[c]), _clean(r[n]), num(r[p]), num(r[v]), num(r[a])) for r in rows], columns=["code", "name", "close", "volume", "value"])
        except NotYet as e:
            err = e
        except Exception as e:  # noqa: BLE001
            err = NotYet(f"{path} {d}: {e}")
    raise err


def tpex_trust(d: str) -> pd.DataFrame:
    j = _get(TPEX + "insti/dailyTrade", type="Daily", sect="EW", date=d.replace("-", "/"), id="", response="json")
    f, rows = _table(j.get("tables"), "代號", "買賣超")
    if not rows:
        raise NotYet(f"insti/dailyTrade {d}: 沒有資料")
    c = _ix(f, "代號")
    named = [i for i, x in enumerate(f) if x.startswith("投信") and "買賣超" in x]
    if named:
        t = named[0]
    else:                                   # 欄名只有「買進股數、賣出股數、買賣超股數」重複：外資、外資自營、外資合計、投信…，投信是第 4 組
        t = [i for i, x in enumerate(f) if "買賣超" in x][3]
    return pd.DataFrame([(_clean(r[c]), num(r[t])) for r in rows], columns=["code", "trust"])


# ---------------------------------------------------------------------------
# 儲存
# ---------------------------------------------------------------------------
def read(since: str | None = None) -> pd.DataFrame:
    fs = sorted(market_dir().glob("20*.csv"))
    if since:
        fs = [f for f in fs if f.stem >= since[:7]]
    if not fs:
        return pd.DataFrame(columns=COLS)
    m = pd.concat([pd.read_csv(f, dtype={"code": str, "date": str, "name": str}) for f in fs], ignore_index=True)
    return m[m["date"] >= since] if since else m


def write(new: pd.DataFrame) -> None:
    market_dir().mkdir(parents=True, exist_ok=True)
    for ym, g in new.groupby(new["date"].str[:7]):
        f = market_dir() / f"{ym}.csv"
        if f.exists():
            g = pd.concat([pd.read_csv(f, dtype={"code": str, "date": str, "name": str}), g], ignore_index=True)
        g = g.drop_duplicates(["date", "code"], keep="last").sort_values(["date", "code"])
        g[COLS].to_csv(f, index=False, encoding="utf-8")


def again(fn, d: str, tries: int = 3, wait: float = 6.0) -> pd.DataFrame:
    """櫃買中心忙的時候會回空表：等幾秒再要，還是空的才當作沒公布。"""
    for i in range(tries):
        try:
            return fn(d)
        except NotYet:
            if i == tries - 1:
                raise
            time.sleep(wait * (i + 1))
    raise AssertionError


def one_day(d: str, codes: set[str]) -> pd.DataFrame:
    """抓一天。上市行情沒公布就整天跳過；投信或上櫃缺了先留空，下次再補。"""
    q, idx = twse_quotes(d)
    parts, trust, miss = [q], [], []
    for name, fn, box in (("上櫃行情", tpex_quotes, parts), ("上市投信", twse_trust, trust), ("上櫃投信", tpex_trust, trust)):
        try:
            box.append(fn(d) if fn is twse_trust else again(fn, d))
        except Exception as e:  # noqa: BLE001
            miss.append(f"{name}（{e}）")
    q = pd.concat(parts, ignore_index=True)
    q = q[q["code"].isin(codes)].drop_duplicates("code")
    if trust:
        q = q.merge(pd.concat(trust, ignore_index=True).drop_duplicates("code"), on="code", how="left")
    else:
        q["trust"] = np.nan
    if len(trust) == 2:
        q["trust"] = q["trust"].fillna(0.0)          # 兩份都到了、名單上沒有＝當天沒有法人買賣
    q["vwap"] = (q["value"] / q["volume"].where(q["volume"] > 0)).round(4)
    for k, v in idx.items():
        q.loc[len(q)] = {"code": k, "name": k, "close": v, "volume": np.nan, "value": np.nan, "trust": np.nan, "vwap": np.nan}
    q["date"] = d
    if miss:
        print(f"   {d} 缺 {'、'.join(miss)}", flush=True)
    return q[COLS]


def complete(m: pd.DataFrame, d: str) -> bool:
    g = m[m["date"] == d]
    s = g[~g["code"].isin(["TAIEX", "TRI"])]
    most = m.groupby("date").size().max() if len(m) else 0          # 上櫃行情整批缺的時候，檔數會少兩成以上
    return len(s) > max(100, 0.9 * most) and s["trust"].notna().mean() > 0.95 and {"TAIEX", "TRI"} <= set(g["code"])


def update(days: int = 5, until: str | None = None, minutes: float | None = None) -> list[str]:
    """
    補最近 days 個平日裡還沒到齊的，從最新的日子往回補。回傳這次有寫入的日期。
    官方網站偶爾很慢，超過 minutes 分鐘就不再開始新的一天，讓後面的計算與 commit 一定跑得到；沒補完的下次再補。
    """
    h = store.load_holdings()
    codes = set(h.loc[h["asset"] == "tw_stock", "code"].unique())
    end = pd.Timestamp(until) if until else pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None).normalize()
    span = [x.strftime("%Y-%m-%d") for x in pd.bdate_range(end - pd.Timedelta(days=int(days * 1.6) + 6), end)][-days:]
    minutes = minutes or (6 if days <= 10 else 40)
    have, t0 = read(span[0]), time.monotonic()
    done = []
    for d in reversed(span):
        if complete(have, d):
            continue
        if time.monotonic() - t0 > minutes * 60:
            print(f"   超過 {minutes:g} 分鐘，{d} 以前的下次再補", flush=True)
            break
        try:
            write(one_day(d, codes))
            done.append(d)
            print(f"   {d} 行情與投信寫入", flush=True)
        except NotYet as e:
            print(f"   {d} 跳過：{e}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"   {d} 失敗：{e}", flush=True)
    return done


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--days", type=int, default=5)
    a.add_argument("--until", default=None)
    a.add_argument("--minutes", type=float, default=None, help="最多花幾分鐘（預設：10 天以內 6 分鐘，回補 40 分鐘）")
    x = a.parse_args()
    print(f"📈 官方行情：最近 {x.days} 個平日", flush=True)
    done = update(x.days, x.until, x.minutes)
    print(f"   完成 {len(done)} 天", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
