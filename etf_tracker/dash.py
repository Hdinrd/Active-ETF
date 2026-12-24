# -*- coding: utf-8 -*-
"""
看盤系統「主動 ETF」區塊的每日計算。

  python -m etf_tracker.dash                                   # 用現有持股與行情重算 data/derived/dash/*.json
  python -m etf_tracker.dash --regime 2026-12-24,空頭,弱勢整理   # 順便記下看盤系統當天的盤勢標籤

輸出（每個檔都是 {"rows": [...]}，由 Claude 排程換上看盤系統）
  aetf_meta     資料日、到齊幾檔、申贖資料日
  aetf_builds   建倉中的個股：誰在買、買幾天、金額、庫存均價、建倉前已漲多少
  aetf_stocks   主動 ETF 持有的每一檔：主動 ETF 合計增減對照投信買賣超（誰在買賣）
  aetf_etfs     每檔 ETF 的規模與申贖（規模已對齊到正確日期）
  aetf_score    三種用法的歷史回測與上線後成績
  aetf_ledger   訊號帳本：2026-12-24 起每一筆建倉當天記下，之後不改；滿 20 個交易日計分
另外寫 aetf_brief.json（不放頁面）：推播要用的幾行字，和這次資料到齊了沒有（ok）

定義
  建倉    前一日權重 < 0.25% 時出現主動買進就開始；之後每次主動買進就延長；主動賣出、資料缺口、連 3 個揭露日沒買就結束。
  庫存均價 移動平均成本：首次揭露當期初庫存（用當日均價估值），之後持股增加的部分用當日均價加權，賣出不改均價。
           配股、分割會把舊股數與舊價格一起換算。是估計值，不是 ETF 實際成交價。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import config, core, market, store

BUILD_MAX_W = 0.25          # 前一日權重低於這個才算「開始建倉」
IDLE_END = 3                # 連幾個揭露日沒買就結束
LIVE_FROM = "2026-12-24"    # 帳本從這天開始
HOLD = 20                   # 計分天期（交易日）
COST = 0.6                  # 一趟來回成本 %，和看盤系統的訊號成績單相同
TPE = timezone(timedelta(hours=8))


def out_dir():
    return config.DERIVED_DIR / "dash"


def ledger_file():
    return config.DATA_DIR / "ledger" / "builds.csv"


def regime_file():
    return config.DATA_DIR / "ledger" / "regime.csv"


def gate(trend, scene):
    """跟單開關：趨勢是多頭、而且盤勢情景不是「多頭警訊」才開；沒有標籤回 None。和看盤系統頁面同一條規則。"""
    return None if not trend else trend == "多頭" and scene != "多頭警訊"


def r_(v, k=2):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), k)


# ---------------------------------------------------------------------------
# 價格面板：全部換成「現在的股本」基準
# ---------------------------------------------------------------------------
def price_panel(h: pd.DataFrame, etf_daily: pd.DataFrame, ev: pd.DataFrame, mk: pd.DataFrame):
    """
    回傳 vwap、close 兩個面板（日期 × 代號）、大盤含息指數、每一格的來源。
    2026-10-08 以前用 yfinance 還原日 K（均價用 (高+低+收)/3 近似），之後用官方當日均價；
    官方資料缺的日子、yfinance 沒有的代號，用「權重 × 規模 ÷ 股數」從持股回推（估）。
    """
    f = config.DATA_DIR / "prices" / "prices.csv.gz"
    vw, cl, tri = [], [], pd.Series(dtype=float, index=pd.Index([], dtype=object))
    last, known = "", set()
    if f.exists():
        px = pd.read_csv(f, dtype={"code": str, "date": str, "market": str})
        px = px[px["close"] > 0]
        a = px["adj_close"] / px["close"]
        px = px.assign(vw=(px["high"] + px["low"] + px["close"]) / 3 * a, cl=px["adj_close"])
        last, known = px["date"].max(), set(px["code"].unique())
        vw.append(px.pivot_table(index="date", columns="code", values="vw"))
        cl.append(px.pivot_table(index="date", columns="code", values="cl"))
    # 回推價（規模要對齊：第 d 天的規模是第 d+1 天公布的）
    d = etf_daily.sort_values(["etf", "date"]).assign(aum=lambda x: x.groupby("etf")["aum_100m"].shift(-1) * 1e8)
    t = h[(h["asset"] == "tw_stock") & (h["weight"] >= 0.3) & (h["shares"] > 0) & ((h["date"] > last) | ~h["code"].isin(known))]
    t = t.merge(d[["etf", "date", "aum"]], on=["etf", "date"], how="left").dropna(subset=["aum"])
    t = t.assign(p=t["weight"] / 100 * t["aum"] / t["shares"]).sort_values(["date", "code", "weight"], ascending=[True, True, False])
    imp = t.groupby(["date", "code"]).head(3).groupby(["date", "code"])["p"].median().unstack()
    m = mk[mk["date"] > last] if len(mk) else mk
    offc = m.pivot_table(index="date", columns="code", values="close") if len(m) else pd.DataFrame()
    offv = m.pivot_table(index="date", columns="code", values="vwap") if len(m) else pd.DataFrame()
    c2 = offc.combine_first(imp) if len(offc) else imp
    v2 = offv.combine_first(c2) if len(offv) else c2
    if "TRI" in offc:
        tri = offc["TRI"].dropna().sort_index()
    # 之後才發生的股本變動：把舊價格除以倍數
    for date, code, k in ev[["date", "code", "factor"]].itertuples(index=False):
        for p in (c2, v2):
            if code in p.columns:
                p.loc[p.index < date, code] = p.loc[p.index < date, code] / k
        if date > last:
            for p in vw + cl:
                if code in p.columns:
                    p[code] = p[code] / k
    vwap = pd.concat(vw + [v2]).groupby(level=0).first().sort_index()       # 同一天兩邊都有時：yfinance 有值就用它，沒有才用回推
    close = pd.concat(cl + [c2]).groupby(level=0).first().sort_index()
    return vwap, close, tri


def share_factor(ev: pd.DataFrame) -> dict[str, list[tuple[str, float]]]:
    out: dict[str, list[tuple[str, float]]] = {}
    for date, code, k in ev[["date", "code", "factor"]].itertuples(index=False):
        out.setdefault(code, []).append((date, float(k)))
    return out


def to_current_basis(h: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """把每一天的股數換成現在的股本基準。"""
    s = h[(h["asset"] == "tw_stock") & (h["shares"] > 0)][["etf", "date", "code", "name", "weight", "shares"]].drop_duplicates(["etf", "date", "code"]).copy()
    s["adj"] = s["shares"].astype(float)
    for code, xs in share_factor(ev).items():
        for date, k in xs:
            i = (s["code"] == code) & (s["date"] < date)
            s.loc[i, "adj"] *= k
    return s


def inventory_cost(s: pd.DataFrame, vwap: pd.DataFrame) -> pd.DataFrame:
    """每檔 ETF × 個股的庫存均價（移動平均成本）。"""
    out = []
    for etf, g in s.groupby("etf"):
        W = g.pivot_table(index="date", columns="code", values="adj", aggfunc="sum").fillna(0.0)
        V = vwap.reindex(index=W.index.union(vwap.index)).sort_index().ffill(limit=5).reindex(index=W.index, columns=W.columns).values
        S = W.values
        c = np.where(S[0] > 0, V[0], np.nan)
        C = np.full(S.shape, np.nan)
        C[0] = c
        for i in range(1, len(S)):
            ds = S[i] - S[i - 1]
            prev = np.where(np.isnan(c), V[i], c)
            v = np.where(np.isnan(V[i]), prev, V[i])
            new = np.where(ds > 0.5, (prev * S[i - 1] + v * ds) / np.where(S[i] > 0, S[i], 1), prev)
            c = np.where(S[i] > 0, new, np.nan)
            C[i] = c
        o = pd.DataFrame(C, index=W.index, columns=W.columns).stack().rename("cost").reset_index()
        o["etf"] = etf
        out.append(o)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------
# 建倉事件
# ---------------------------------------------------------------------------
def build_events(changes: pd.DataFrame) -> pd.DataFrame:
    """每檔 ETF × 個股的建倉段。end = open 代表截至該 ETF 最新揭露日還在建倉。"""
    tw = changes[(changes["asset"] == "tw_stock") & changes["valid"]].sort_values("date")
    ev = []
    for (etf, code), g in tw.groupby(["etf", "code"], sort=False):
        on, idle, last = False, 0, None
        for d, pdate, act, wp, wc in zip(g["date"].values, g["prev_date"].values, g["action"].values, g["w_prev"].values, g["w_cur"].values):
            buy, sell = act in core.BUY_ACTIONS, act in core.SELL_ACTIONS
            if on:
                e = ev[-1]
                if last != pdate or sell:
                    e["end"], on = ("gap" if last != pdate else "sell"), False
                elif buy:
                    e["buy_days"] += 1
                    e["last_buy"], idle = d, 0
                else:
                    idle += 1
                    if idle >= IDLE_END:
                        e["end"], on = "idle", False
            if not on and buy and wp < BUILD_MAX_W:
                on, idle = True, 0
                ev.append({"etf": etf, "code": code, "date": d, "last_buy": d, "buy_days": 1, "end": "open"})
            last = d
    return pd.DataFrame(ev, columns=["etf", "code", "date", "last_buy", "buy_days", "end"])


# ---------------------------------------------------------------------------
# 帳本：只新增、不改寫
# ---------------------------------------------------------------------------
def log_regime(text: str | None) -> pd.DataFrame:
    f = regime_file()
    old = pd.read_csv(f, dtype=str) if f.exists() else pd.DataFrame(columns=["date", "trend", "scene"])
    if text:
        p = [x.strip() for x in text.replace("｜", ",").split(",")]
        if len(p) >= 2 and len(p[0]) == 10 and p[0] not in set(old["date"]):
            old.loc[len(old)] = [p[0], p[1], p[2] if len(p) > 2 else ""]
            f.parent.mkdir(parents=True, exist_ok=True)
            old.sort_values("date").to_csv(f, index=False, encoding="utf-8")
    return old


def log_builds(ev: pd.DataFrame, asof: str, names: dict, now: str) -> pd.DataFrame:
    f = ledger_file()
    cols = ["date", "code", "name", "etfs", "logged_at"]
    old = pd.read_csv(f, dtype=str) if f.exists() else pd.DataFrame(columns=cols)
    n = ev[(ev["date"] >= LIVE_FROM) & (ev["date"] <= asof)]
    if len(n):
        n = n.groupby(["date", "code"])["etf"].agg(lambda x: "、".join(sorted(set(x)))).rename("etfs").reset_index()
        have = set(zip(old["date"], old["code"]))
        n = n[np.array([(a, b) not in have for a, b in zip(n["date"], n["code"])], dtype=bool)]
        if len(n):
            n = n.assign(name=n["code"].map(names).fillna(n["code"]), logged_at=now)
            old = pd.concat([old, n[cols]], ignore_index=True)
            f.parent.mkdir(parents=True, exist_ok=True)
            old.sort_values(["date", "code"]).to_csv(f, index=False, encoding="utf-8")
    return old


def score_ledger(led: pd.DataFrame, close: pd.DataFrame, tri: pd.Series, reg: pd.DataFrame) -> list[dict]:
    """建倉隔天收盤進場，抱 HOLD 個交易日；和加權股價報酬指數比。日曆用官方行情有的日子。"""
    cal = [d for d in tri.index]
    pos = {d: i for i, d in enumerate(cal)}
    lab = {a: (b, c) for a, b, c in reg[["date", "trend", "scene"]].itertuples(index=False)} if len(reg) else {}
    rows = []
    for x in led.itertuples(index=False):
        t = pos.get(x.date)
        tr, sc = lab.get(x.date, ("", ""))
        r = {"id": f"{x.date}-{x.code}", "date": x.date, "code": x.code, "name": x.name, "etfs": x.etfs, "trend": tr or "", "scene": sc if isinstance(sc, str) else "",
             "entry_date": "", "entry": None, "days": 0, "ret": None, "ex": None, "state": "等隔天收盤"}
        if t is not None and t + 1 < len(cal) and isinstance(x.logged_at, str) and x.logged_at >= f"{cal[t + 1]} 13:00":
            r.update(entry_date=cal[t + 1], state="太晚，不計分")        # 隔天收盤前才拿到持股：當時買不到
        elif t is not None and t + 1 < len(cal) and x.code in close.columns:
            e, z = cal[t + 1], cal[min(t + 1 + HOLD, len(cal) - 1)]
            pe, pz = close.at[e, x.code] if e in close.index else np.nan, close[x.code].reindex(cal).ffill().at[z]
            if np.isfinite(pe) and np.isfinite(pz):
                ret = pz / pe - 1
                n = pos[z] - pos[e]
                r.update(entry_date=e, entry=r_(pe), days=n, ret=r_(ret * 100), ex=r_((ret - (tri[z] / tri[e] - 1)) * 100), state="已計分" if n >= HOLD else "進行中")
        rows.append(r)
    return rows


# ---------------------------------------------------------------------------
# 推播用的幾行字
# ---------------------------------------------------------------------------
def md(d: str) -> str:
    return f"{int(d[5:7])}/{int(d[8:10])}" if d else "—"


def pct(v) -> str:
    return "—" if v is None else f"{v:+.1f}%".replace("-", "−")


def brief(m: dict, builds: list[dict], new: pd.DataFrame, names: dict, ledger: list[dict], reg: pd.DataFrame, cal: list[str]) -> dict:
    """平常兩三行；開關翻轉、到期計分、資料沒到齊才多。"""
    asof = m["asof"]
    lab = {a: (b, c if isinstance(c, str) else "") for a, b, c in reg[["date", "trend", "scene"]].itertuples(index=False)} if len(reg) else {}
    tr, sc = lab.get(asof, ("", ""))
    now, before = gate(tr, sc), [gate(*lab[d]) for d in sorted(lab) if d < asof]
    flip = "" if now is None or not before or before[-1] == now else ("【跟單開關打開】" if now else "【跟單開關關閉】")
    sw = "標籤未到" if now is None else f"{'開' if now else '關'}（{tr}{'・' + sc if sc else ''}）"
    out = [f"{flip}主動 ETF {md(asof)}（{m['n_ok']}/{m['n_tw']} 檔到齊）｜跟單開關 {sw}｜建倉中 {m['n_builds']} 檔，{m['n_multi']} 檔有 2 家以上"]
    tot = {r["code"]: r["n"] for r in builds}
    g = sorted(((c, sorted(set(x))) for c, x in new.groupby("code")["etf"]), key=lambda z: (-tot.get(z[0], 0), -len(z[1]), z[0]))
    if g:
        who = lambda e: "、".join(e) if len(e) <= 2 else f"{len(e)} 家"  # noqa: E731
        out.append("今天開始建倉：" + "、".join(f"{names.get(c, c)}（{who(e)}{f' 加入，共 {tot[c]} 家' if tot.get(c, 0) > len(e) else ''}）" for c, e in g[:6]) + (f"，共 {len(g)} 檔" if len(g) > 6 else ""))
    else:
        out.append("今天沒有新的建倉")
    multi = [r for r in builds if r["n"] >= 2][:5]
    if multi:
        out.append("多家一起建倉：" + "、".join(f"{r['name']} {r['n']} 家（離均價 {pct(r['gap'])}）" for r in multi))
    pos = {d: i for i, d in enumerate(cal)}
    done = [r for r in ledger if r["state"] == "已計分"]
    due = [r for r in done if pos.get(r["entry_date"], -99) + HOLD == len(cal) - 1]
    if due:
        avg = lambda xs, k: float(np.mean([x[k] for x in xs]))  # noqa: E731
        out.append(f"名單到期計分 {len(due)} 筆：平均 {pct(avg(due, 'ret'))}，比大盤 {pct(avg(due, 'ex'))}；上線後累計 {len(done)} 筆，比大盤 {pct(avg(done, 'ex'))}")
    miss = ([f"持股還沒更新：{m['late']}"] if m["late"] else []) + ([] if m["trust_ok"] and m["trust_cov"] >= 95 else ["投信買賣超未到齊"]) + ([] if m["market_asof"] == asof else [f"官方行情只到 {md(m['market_asof'])}"])
    if miss:
        out.append("⚠ " + "；".join(miss))
    return {"asof": asof, "generated_at": m["generated_at"], "ok": not miss and now is not None, "lines": out}


# ---------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------
def compute(regime: str | None = None, now: datetime | None = None, write: bool = True) -> dict[str, list[dict]]:
    now = now or datetime.now(TPE)
    stamp = now.strftime("%Y-%m-%d %H:%M")
    h, ed, lst = store.load_holdings(), store.read_etf_daily(), store.read_etf_list()
    changes, flows = core.compute_changes(h, ed)
    pairs = core.build_pairs(h, core.trading_calendar(h, ed))
    ev_share = core.share_events(h, pairs)
    mk = market.read()
    vwap, close, tri = price_panel(h, ed, ev_share, mk)
    s = to_current_basis(h, ev_share)

    # 台股型 ETF：最近一次揭露裡，股票部位八成以上是台股（海外型晚一天揭露，不拿來判斷建倉）
    last_by = h.groupby("etf")["date"].max()
    cur = h.merge(last_by.rename("date").reset_index(), on=["etf", "date"])
    w_tw = cur[cur["asset"] == "tw_stock"].groupby("etf")["weight"].sum()
    w_fx = cur[cur["asset"] == "foreign_stock"].groupby("etf")["weight"].sum()
    tw_etfs = sorted(e for e in last_by.index if w_tw.get(e, 0) >= 0.8 * (w_tw.get(e, 0) + w_fx.get(e, 0)) and w_tw.get(e, 0) >= 30)
    # 資料日：一半以上的台股型 ETF 已更新到的最新日期
    cnt = last_by[tw_etfs]
    days = sorted(h["date"].unique())
    asof = next(d for d in reversed(days) if (cnt >= d).mean() >= 0.5)
    n_ok = int((cnt >= asof).sum())

    # 名稱：官方簡稱優先
    names = dict(zip(s["code"], s["name"]))
    if len(mk):
        x = mk[~mk["code"].isin(["TAIEX", "TRI"])].dropna(subset=["name"]).drop_duplicates("code", keep="last")
        names.update(dict(zip(x["code"], x["name"].str.replace("*", "", regex=False))))

    ev = build_events(changes)
    cost = inventory_cost(s, vwap)
    hist = close[close.index <= asof]
    px = hist.ffill(limit=3).iloc[-1]
    px_day = {c: hist[c].last_valid_index() for c in hist.columns}
    adv = None
    if len(mk):
        q = mk[(mk["date"] <= asof) & mk["value"].notna()]
        ds = sorted(q["date"].unique())[-20:]
        if len(ds) >= 10:
            adv = q[q["date"].isin(ds)].groupby("code")["value"].sum() / len(ds)
    cal = [d for d in hist.index if hist.loc[d].notna().sum() > 100]
    pos = {d: i for i, d in enumerate(cal)}
    # 大盤含息：官方報酬指數；更早的日子用加權指數（只用在「建倉前已漲」）
    mkt = tri.copy()
    if "TAIEX" in close.columns:
        t2 = close["TAIEX"].dropna()
        early = t2[t2.index < (mkt.index[0] if len(mkt) else "9")]
        if len(early) and len(mkt) and mkt.index[0] in t2.index:
            mkt = pd.concat([early * (mkt.iloc[0] / t2[mkt.index[0]]), mkt])
        elif not len(mkt):
            mkt = t2
    mkt = mkt[~mkt.index.duplicated()].sort_index()

    def excess(code, a, b):
        """a、b 是交易日位置；個股減大盤，百分點。"""
        if a < 0 or b >= len(cal) or code not in hist.columns:
            return None
        p, m = hist[code].reindex(cal).ffill(limit=3), mkt.reindex(cal).ffill(limit=3)
        v = (p.iloc[b] / p.iloc[a] - 1) - (m.iloc[b] / m.iloc[a] - 1)
        return r_(v * 100, 1)

    # ---- 建倉中 ----
    tw = changes[(changes["asset"] == "tw_stock") & changes["valid"]]
    buys = tw[tw["action"].isin(core.BUY_ACTIONS)]
    op = ev[(ev["end"] == "open") & ev["etf"].isin(tw_etfs) & (ev["etf"].map(last_by) >= asof)]
    lastcost = cost.merge(last_by.rename("date").reset_index(), on=["etf", "date"]).merge(s[["etf", "date", "code", "adj", "weight"]], on=["etf", "date", "code"], how="left")
    builds = []
    for code, g in op.groupby("code"):
        start = g["date"].min()
        b = pd.concat([buys[(buys["etf"] == e) & (buys["code"] == code) & (buys["date"] >= d)] for e, d in zip(g["etf"], g["date"])])
        p = b["date"].map(lambda d: vwap.at[d, code] if code in vwap.columns and d in vwap.index else np.nan)
        amt = float((b["active_delta"] * p.fillna(px.get(code, np.nan))).sum(min_count=1))
        k = lastcost[(lastcost["code"] == code) & lastcost["etf"].isin(g["etf"])]
        k = k.dropna(subset=["cost"])
        c = float((k["cost"] * k["adj"]).sum() / k["adj"].sum()) if k["adj"].sum() > 0 else np.nan
        cp = px.get(code, np.nan)
        t = pos.get(start)
        builds.append({
            "code": code, "name": names.get(code, code), "n": int(g["etf"].nunique()), "etfs": "、".join(sorted(g["etf"])),
            "start": start, "span": (len(cal) - 1 - t) if t is not None else None, "buy_days": int(b["date"].nunique()), "last_buy": g["last_buy"].max(),
            "amt": r_(amt / 1e8, 2), "part": r_(amt / adv[code] * 100, 1) if adv is not None and code in adv.index and adv[code] > 0 else None,
            "cost": r_(c), "close": r_(cp), "gap": r_((cp / c - 1) * 100, 1) if c == c and cp == cp else None,
            "pre10": excess(code, t - 11, t - 1) if t is not None else None, "since": excess(code, t, len(cal) - 1) if t is not None else None,
            "close_date": px_day.get(code) or ""})
    builds.sort(key=lambda r: (-r["n"], -(r["amt"] or 0)))

    # ---- 個股：主動 ETF 合計 vs 投信 ----
    P = s.pivot_table(index="date", columns=["etf", "code"], values="adj", aggfunc="sum")
    full = sorted(set(P.index) | set(cal))
    P = P.reindex(full)
    for e in P.columns.get_level_values(0).unique():        # 揭露日沒有這檔＝0；還沒揭露的日子沿用前一筆
        own = h.loc[h["etf"] == e, "date"].unique()
        sub = P[e].copy()
        sub.loc[sub.index.isin(own)] = sub.loc[sub.index.isin(own)].fillna(0.0)
        P[e] = sub.ffill(limit=3).values
    P = P[P.index <= asof].fillna(0.0)
    tot = P.T.groupby(level=1).sum().T
    dts = [d for d in tot.index if d in pos][-21:]
    trust = mk[mk["date"] <= asof].pivot_table(index="date", columns="code", values="trust") if len(mk) else pd.DataFrame()
    td = list(trust.index[-5:]) if len(trust) else []
    same = len(td) == 5 and len(dts) >= 6 and td == dts[-5:]
    day = mk[(mk["date"] == asof) & ~mk["code"].isin(["TAIEX", "TRI"])] if len(mk) else mk
    cover = r_(day["trust"].notna().mean() * 100, 0) if len(day) else 0.0        # 上櫃投信有時晚到：只有上市的話約 77
    hold_now = tot.iloc[-1]
    peak20 = P.loc[dts].max()
    wlast = s.merge(last_by.rename("date").reset_index(), on=["etf", "date"]).set_index(["etf", "code"])["weight"]
    lc = lastcost.dropna(subset=["cost"])
    allc = lc.assign(v=lc["cost"] * lc["adj"]).groupby("code").agg(v=("v", "sum"), q=("adj", "sum"), n=("etf", "nunique"))
    stocks = []
    for code in sorted(tot.columns):
        if hold_now[code] <= 0 and tot[code].loc[dts].max() <= 0:
            continue
        d5 = P.xs(code, axis=1, level=1).loc[[dts[-6], dts[-1]]] if len(dts) >= 6 else None
        chg = (d5.iloc[1] - d5.iloc[0]) / 1000 if d5 is not None else pd.Series(dtype=float)
        chg = chg[chg.abs() >= 1].sort_values(key=abs, ascending=False)
        who = "、".join(f"{e} {'+' if v > 0 else '−'}{abs(v):,.0f}" for e, v in chg.head(4).items())
        pk, nowp = peak20.xs(code, level=1) / 1000, P.iloc[-1].xs(code, level=1) / 1000
        done = [f"{e}（{pk[e]:,.0f}→{nowp[e]:,.0f} 張）" for e in pk.index
                if pk[e] * 1000 * (px.get(code, 0) or 0) >= 1e8 and nowp[e] <= 0.15 * pk[e] and (wlast.get((e, code), 0.0) or 0.0) <= 0.15]
        cp, cst = px.get(code, np.nan), (allc.at[code, "v"] / allc.at[code, "q"]) if code in allc.index and allc.at[code, "q"] > 0 else np.nan
        stocks.append({
            "code": code, "name": names.get(code, code), "n": int((nowp > 0).sum()), "hold": r_(hold_now[code] / 1000, 0),
            "a1": r_((tot[code].iloc[-1] - tot[code].loc[dts[-2]]) / 1000, 0) if len(dts) >= 2 else None,
            "a5": r_(float(chg.sum()), 0) if d5 is not None else None,
            "t1": r_(trust.at[td[-1], code] / 1000, 0) if td and code in trust.columns else None,
            "t5": r_(trust.loc[td, code].sum() / 1000, 0) if same and code in trust.columns and trust.loc[td, code].notna().all() else None,
            "who": who, "done": "、".join(done), "cost": r_(cst), "close": r_(cp), "gap": r_((cp / cst - 1) * 100, 1) if cst == cst and cp == cp else None,
            "days": r_(hold_now[code] * cp / adv[code], 1) if adv is not None and code in adv.index and adv[code] > 0 and cp == cp else None})
    stocks.sort(key=lambda r: -abs((r["a5"] or 0) * (r["close"] or 0)))

    # ---- ETF 申贖（規模對齊後，最新一筆要等隔天的規模） ----
    f = flows.sort_values(["etf", "date"]).copy()
    f["prev"] = f.groupby("etf")["aum_ntd"].shift(1)
    f["amt"] = (f["units_chg"].where(f["units_chg"].abs() < 0.5) * f["prev"]) / 1e8
    nm = dict(zip(lst["etf"], lst["name"]))
    etfs = []
    for e in tw_etfs:
        g = f[(f["etf"] == e) & f["amt"].notna()]
        if g.empty:
            continue
        a = ed[ed["etf"] == e].sort_values("date").dropna(subset=["aum_100m"])
        etfs.append({"etf": e, "name": nm.get(e, e), "holdings": last_by[e], "aum": r_(a["aum_100m"].iloc[-1], 0), "flow_date": g["date"].iloc[-1],
                     "f1": r_(g["amt"].iloc[-1], 1), "f1p": r_(g["units_chg"].iloc[-1] * 100), "f5": r_(g["amt"].tail(5).sum(), 1), "f20": r_(g["amt"].tail(20).sum(), 1),
                     "building": int((op["etf"] == e).sum())})
    etfs.sort(key=lambda r: -(r["aum"] or 0))
    fd = max((r["flow_date"] for r in etfs), default="")

    # ---- 帳本與成績 ----
    reg = log_regime(regime) if write else (pd.read_csv(regime_file(), dtype=str) if regime_file().exists() else pd.DataFrame(columns=["date", "trend", "scene"]))
    led = log_builds(ev[ev["etf"].isin(tw_etfs)], asof, names, stamp) if write else pd.DataFrame(columns=["date", "code", "name", "etfs", "logged_at"])
    ledger = score_ledger(led, close, tri[tri.index <= asof], reg)
    sf = config.DATA_DIR / "backtest" / "score_static.json"
    score = json.loads(sf.read_text(encoding="utf-8"))["rows"] if sf.exists() else []

    meta = [{"asof": asof, "n_ok": n_ok, "n_tw": len(tw_etfs), "late": "、".join(e for e in tw_etfs if last_by[e] < asof), "market_asof": max((d for d in tri.index if d <= asof), default=""),
             "close_asof": max((r["close_date"] for r in builds), default=""), "trust_asof": td[-1] if td else "", "trust_ok": bool(same), "trust_cov": cover, "flow_asof": fd,
             "flow_total": r_(sum(r["f1"] for r in etfs if r["flow_date"] == fd), 0), "n_builds": len(builds), "n_multi": sum(r["n"] >= 2 for r in builds),
             "ledger_n": len(ledger), "ledger_done": sum(r["state"] == "已計分" for r in ledger), "generated_at": now.isoformat(timespec="seconds")}]
    note = brief(meta[0], builds, ev[(ev["date"] == asof) & ev["etf"].isin(tw_etfs)], names, ledger, reg, list(tri[tri.index <= asof].index))
    out = {"aetf_meta": meta, "aetf_builds": builds, "aetf_stocks": stocks, "aetf_etfs": etfs, "aetf_score": score, "aetf_ledger": ledger}
    if write:
        od = out_dir()
        od.mkdir(parents=True, exist_ok=True)
        for k, v in out.items():
            # 空表放一列佔位 {"none": 1}：頁面不接受沒有列的資料檔，讀的時候會濾掉
            (od / f"{k}.json").write_text(json.dumps({"rows": v or [{"none": 1}]}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        (od / "aetf_brief.json").write_text(json.dumps(note, ensure_ascii=False, indent=0), encoding="utf-8")
    return out | {"aetf_brief": note}


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--regime", default=None, help="看盤系統當天的標籤：日期,趨勢,盤勢情景")
    a.add_argument("--data-dir", default=None)
    x = a.parse_args()
    if x.data_dir:
        config.set_data_dir(x.data_dir)
    o = compute(x.regime)
    m = o["aetf_meta"][0]
    print(f"主動 ETF 區塊：{m['asof']}，{m['n_ok']}/{m['n_tw']} 檔到齊，建倉中 {m['n_builds']} 檔（{m['n_multi']} 檔有 2 家以上），行情 {m['market_asof']}，投信 {m['trust_asof']}，帳本 {m['ledger_n']} 筆")
    print("\n".join(o["aetf_brief"]["lines"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
