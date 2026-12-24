# -*- coding: utf-8 -*-
"""
主動 ETF 三種用法的回測，依看盤系統的盤勢標籤分開看：跟建倉、買在庫存均價附近、等 ETF 倒完再買。

  python -m etf_tracker.backtest_regime          # → data/backtest/score_static.json（看盤系統「主動 ETF」的成績表）
                                                 #   data/backtest/regime_periods.csv（分期間、分 ETF）

時點：T 日收盤後才知道 T 日持股 → T+1 收盤進場，抱 20 個交易日收盤出場。沒扣成本，成本 0.6% 另外比。
價格：2026-10-08 以前是 yfinance 還原日 K；之後優先用官方收盤（data/market），沒有的日子用
      「權重 × 規模 ÷ 股數」從持股回推（估，和 46 檔真實收盤比，1–99 百分位誤差在 1% 左右）。
大盤：加權股價報酬指數（含息）。標籤：data/backtest/regime_labels.csv，2026/12/24 從看盤系統匯出。
同類比較：同一天「beta 三分位 × 20 日漲幅五分位 × 成交值三分位」同一格的其他持股。
區間：以交易日為單位的區塊拔靴（區塊 20 天、4,000 次、固定種子），每筆等權。
判定：和看盤系統的訊號成績單相同（獨立事件用不重疊的 20 日窗計數）。
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from . import config, core, dash, market, store

H, B, COST = 20, 4000, 0.006


class Panel:
    def __init__(self):
        bt = config.DATA_DIR / "backtest"
        lab = pd.read_csv(bt / "regime_labels.csv", dtype={"date": str}).set_index("date")
        h, ed = store.load_holdings(), store.read_etf_daily()
        self.changes, _ = core.compute_changes(h, ed)
        ev = core.share_events(h, core.build_pairs(h, core.trading_calendar(h, ed)))
        mk = market.read()
        _, close, _ = dash.price_panel(h, ed, ev, mk)
        last = str(lab.index.max())
        px = pd.read_csv(config.DATA_DIR / "prices" / "prices.csv.gz", dtype={"code": str, "date": str})
        # 交易日曆：個股有收盤的日子（yfinance 缺 2025-08-01）
        self.cal = [d for d in close.index if "2025-03-24" <= d <= last and close.loc[d].notna().sum() > 100]
        cl = close.reindex(self.cal)
        self.real_until = px["date"].max()
        r = cl / cl.shift(1) - 1
        est = pd.Series(self.cal, index=self.cal) > self.real_until
        r = r.mask((r.abs() > 0.105) & est.values[:, None], 0.0)              # 回推價的跳動
        nav = (1 + r.fillna(0)).cumprod()
        self.nav = nav.where(cl.notna().cummax() & cl.notna()[::-1].cummax()[::-1])
        tri = pd.read_csv(bt / "taiex_tri.csv", dtype={"date": str}).set_index("date")["tri"].reindex(self.cal)
        t = lab["taiex"].reindex(self.cal).ffill()
        mr = (tri / tri.shift(1) - 1).where(tri.notna() & tri.shift(1).notna(), t / t.shift(1) - 1)
        self.mkt = (1 + mr.fillna(0)).cumprod()
        self.beta = r.rolling(120, min_periods=60).cov(mr).div(mr.rolling(120, min_periods=60).var(), axis=0)
        self.mom = self.nav / self.nav.shift(20) - 1
        val = (px.assign(v=px["close"] * px["volume"]).pivot_table(index="date", columns="code", values="v")).rolling(20, min_periods=10).mean()
        self.adv = val.reindex(self.cal).ffill().reindex(columns=self.nav.columns)
        self.trend, self.scene = lab["trend"].reindex(self.cal).ffill(), lab["scene"].reindex(self.cal).ffill()
        self.pos = {d: i for i, d in enumerate(self.cal)}
        self.col = {c: i for i, c in enumerate(self.nav.columns)}
        tw = self.changes[(self.changes["asset"] == "tw_stock") & self.changes["valid"]]
        self.pool = tw[(tw["s_cur"] > 0) & (tw["w_cur"] >= 0.05)][["date", "code"]].drop_duplicates()
        self.tw, self.h, self.share_ev, self.close = tw, h, ev, cl
        self.cost = dash.inventory_cost(dash.to_current_basis(h, ev), dash.price_panel(h, ed, ev, mk)[0])

    def attach(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df.copy()
        # T 日沒有股價（yfinance 缺 2025-08-01）就對到前一個有股價的日子，進場仍是 T 之後的第一個收盤
        x["t"], x["c"] = np.searchsorted(self.cal, x["date"].values, side="right") - 1, x["code"].map(self.col)
        x = x[(x["t"] >= 0) & (x["date"] <= self.cal[-1])]
        x = x.dropna(subset=["t", "c"]).astype({"t": int, "c": int})
        x = x[x["t"] + 1 + H < len(self.cal)]
        e, c, N, M = x["t"].values + 1, x["c"].values, self.nav.values, self.mkt.values
        x["r"], x["rm"] = N[e + H, c] / N[e, c] - 1, M[e + H] / M[e] - 1
        for k in ("beta", "mom", "adv"):
            x[k] = getattr(self, k).values[x["t"].values, c]
        x["ex"] = x["r"] - x["rm"]
        x["trend"], x["scene"] = self.trend.values[x["t"].values], self.scene.values[x["t"].values]
        return x.dropna(subset=["r"])


def cells(U: pd.DataFrame) -> pd.DataFrame:
    U = U.dropna(subset=["beta", "mom", "adv"]).copy()
    for k, q in (("beta", 3), ("mom", 5), ("adv", 3)):
        U["q_" + k] = U.groupby("t")[k].transform(lambda s, q=q: np.minimum(np.ceil(s.rank(method="first", pct=True) * q) - 1, q - 1))
    return U


KEY = ["t", "q_beta", "q_mom", "q_adv"]


def with_match(P: Panel, sig: pd.DataFrame) -> pd.DataFrame:
    """加上「比同類」：同一格裡不含訊號股的平均。"""
    s, U = P.attach(sig), cells(P.attach(P.pool))
    on = set(zip(s["t"], s["c"]))
    U["is"] = [(a, b) in on for a, b in zip(U["t"], U["c"])]
    bench = U[~U["is"]].groupby(KEY)["r"].mean().rename("rc")
    s = s.merge(U[KEY + ["c"]], on=["t", "c"], how="left").merge(bench, left_on=KEY, right_index=True, how="left")
    s["match"] = s["r"] - s["rc"]
    return s


def boot(x: pd.DataFrame, col: str, n_cal: int, seed: int = 7) -> tuple[float, float, float]:
    z = x.dropna(subset=[col])
    S, N = np.zeros(n_cal), np.zeros(n_cal)
    np.add.at(S, z["t"].values, z[col].values)
    np.add.at(N, z["t"].values, 1)
    a, b = z["t"].min(), z["t"].max()
    S, N = S[a:b + 1], N[a:b + 1]
    n, g = len(S), np.random.default_rng(seed)
    st = g.integers(0, max(1, n - H + 1), (B, n // H + 1))
    ix = np.minimum((st[:, :, None] + np.arange(H)).reshape(B, -1)[:, :n], n - 1)
    num, den = S[ix].sum(1), N[ix].sum(1)
    v = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    return z[col].mean() * 100, float(np.nanpercentile(v, 2.5) * 100), float(np.nanpercentile(v, 97.5) * 100)


def windows(ts) -> int:
    n, last = 0, -10 ** 9
    for t in sorted(set(ts)):
        if t - last >= H:
            n, last = n + 1, t
    return n


def row(P: Panel, i: str, name: str, use: str, x: pd.DataFrame, hindsight: bool = False, note: str = "") -> dict:
    m, lo, hi = boot(x, "ex", len(P.cal))
    mm, ml, mh = boot(x, "match", len(P.cal))
    w = windows(x["t"].values)
    v = ("樣本不足" if w < 10 else "沒有證據" if lo <= 0 <= hi else "待驗證" if (w < 20 or hindsight) else "準但賺不到" if abs(m) < 0.6 else "有證據")
    return {"id": i, "name": name, "use": use, "n": int(len(x)), "windows": w, "ret": round(x["r"].mean() * 100, 1), "up": round((x["r"] > COST).mean() * 100),
            "ex": round(m, 1), "lo": round(lo, 1), "hi": round(hi, 1), "match": round(mm, 1), "mlo": round(ml, 1), "mhi": round(mh, 1),
            "win": round((x["ex"] > COST).mean() * 100), "verdict": v, "note": note, "since": P.cal[x["t"].min()], "until": P.cal[x["t"].max()]}


def main() -> int:
    P = Panel()
    ev = dash.build_events(P.changes)
    one = ev[["date", "code"]].drop_duplicates()
    b = with_match(P, one)
    bull = b[b["trend"] == "多頭"]
    R = [row(P, "build-ok", "跟建倉：多頭、不是警訊", "候選名單", bull[bull["scene"] != "多頭警訊"], note="建倉隔天收盤進場，抱 20 個交易日"),
         row(P, "build-warn", "跟建倉：多頭警訊", "不跟；開關關閉的理由", bull[bull["scene"] == "多頭警訊"], True, "警訊規則 2026/12/24 看過這段資料才定"),
         row(P, "build-weak", "跟建倉：修正與空頭", "只記錄", b[b["trend"] != "多頭"])]

    # 現價離主動 ETF 合計庫存均價 ±3%（至少 2 檔持有、合計 3 億以上）
    s = dash.to_current_basis(P.h, P.share_ev)
    c = P.cost.merge(s[["etf", "date", "code", "adj"]], on=["etf", "date", "code"]).dropna(subset=["cost"])
    c["v"] = c["cost"] * c["adj"]
    a = c.groupby(["date", "code"]).agg(q=("adj", "sum"), v=("v", "sum"), n=("etf", "nunique")).reset_index()
    a["t"], a["i"] = a["date"].map(P.pos), a["code"].map(P.col)
    a = a.dropna(subset=["t", "i"]).astype({"t": int, "i": int})
    a["px"] = P.close.reindex(columns=P.nav.columns).values[a["t"], a["i"]]
    a = a[(a["n"] >= 2) & (a["q"] * a["px"] >= 3e8)]
    a["gap"] = a["px"] / (a["v"] / a["q"]) - 1
    U = cells(P.attach(a[["date", "code", "gap"]]))
    g = U.groupby(KEY)["r"]
    U["match"] = U["r"] - (g.transform("sum") - U["r"]) / (g.transform("count") - 1).replace(0, np.nan)
    R.append(row(P, "near-cost", "買在庫存均價 ±3%：多頭", "不當支撐用", U[(U["trend"] == "多頭") & (U["gap"].abs() <= 0.03)], note="至少 2 檔主動 ETF 持有、合計 3 億以上；每檔每天一筆"))

    # 倒完：單一 ETF 近 20 日最高權重 >= 1%，現在 <= 0.1%，第一天成立
    done = []
    x = P.h[P.h["asset"] == "tw_stock"].drop_duplicates(["etf", "date", "code"])
    for _, z in x.groupby("etf"):
        W = z.pivot(index="date", columns="code", values="weight").fillna(0.0)
        on = (W.rolling(20, min_periods=5).max() >= 1.0) & (W <= 0.1)
        q = (on & ~on.shift(1, fill_value=False)).stack()
        done.append(q[q].reset_index()[["date", "code"]])
    d = with_match(P, pd.concat(done).drop_duplicates())
    R += [row(P, "done-ok", "等 ETF 倒完再買：多頭", "不單獨當進場理由", d[d["trend"] == "多頭"], note="單一 ETF 近 20 日權重曾到 1%、現在 0.1% 以下"),
          row(P, "done-weak", "等 ETF 倒完再買：修正與空頭", "只當賣壓減輕的線索", d[d["trend"] != "多頭"], note="集中在 2026/4 那波反彈")]
    e = with_match(P, ev[["date", "code", "etf"]])
    e = e[e["trend"] == "多頭"]
    R.append(row(P, "build-981", "只跟 00981A 建倉：多頭", "參考", e[e["etf"] == "00981A"], True, "逐檔看只有它的區間在 0 以上，是事後挑的"))

    od = config.DATA_DIR / "backtest"
    (od / "score_static.json").write_text(json.dumps({"rows": R}, ensure_ascii=False, indent=0), encoding="utf-8")
    dt = bull["t"].map(lambda i: P.cal[i])
    rows = [row(P, k, k, "", bull[(dt >= lo) & (dt <= hi)]) for k, lo, hi in (("多頭 2025/5–12", "2025-01-01", "2025-12-31"), ("多頭 2026/1–6", "2026-01-01", "2026-06-30"),
                                                                              ("多頭 2026/7–10", "2026-07-01", "2026-10-31"), ("多頭 全部", "2025-01-01", "2026-12-31"))]
    rows += [row(P, k, f"多頭 只跟 {k}", "", z) for k, z in e.groupby("etf") if len(z) >= 30]
    t = pd.DataFrame(rows).drop(columns=["use", "note"])
    t.to_csv(od / "regime_periods.csv", index=False, encoding="utf-8-sig")
    show = ["name", "n", "windows", "ret", "up", "ex", "lo", "hi", "match", "mlo", "mhi", "win", "verdict"]
    print(pd.DataFrame(R)[show].to_string(index=False))
    print(t[show].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
