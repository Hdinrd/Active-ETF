# 主動式 ETF 每日追蹤 v2

## 跟 v1 差在哪

| | v1 (V1~V13.py) | v2 (`etf_tracker/`) |
|---|---|---|
| 資料來源 | 爬 pocket.tw 網頁表格，只有當天 | 直接呼叫 pocket.tw 底層 API，**可回補成立以來每天的持股** |
| 日期 | 爬蟲執行日 | API 給的**持股日期** |
| 追蹤範圍 | 手動 5 檔 | 自動掃描全部主動式 ETF（目前 32 檔），可在 `config.py` 改 |
| 比對方式 | 所有 ETF 混在一起取最新兩天 | **每檔只跟自己的前一個交易日比**，缺天就不算單日訊號 |
| 申購贖回 | 沒處理，「加碼」有一半以上是被動放大 | 用 `k = 中位數(今日股數/昨日股數)` 扣掉等比例放大 |
| 金額 | 權重 % 直接相加 | 主動股數 × (權重/股數) × 規模 → **新台幣** |
| 排程 | Windows 工作排程 (6/16 後沒跑過) | **GitHub Actions**，電腦不用開 |

## 檔案

```
etf_tracker/
  config.py        所有門檻、路徑、追蹤範圍
  fetch_pocket.py  Playwright 開 pocket.tw → 用頁面的 axios 打 API
  store.py         資料層：data/holdings/{ETF}.csv、驗證
  core.py          主動變化、申贖估計、跨 ETF 彙總、連買天數
  report.py        每日 markdown 報告 + 衍生 CSV
  notify.py        Telegram (token 只從環境變數 / .env 讀)
  run.py           主程式
  market.py        官方行情與投信買賣超（證交所、櫃買中心）→ data/market/YYYY-MM.csv
  dash.py          看盤系統「主動 ETF」區塊的每日計算 → data/derived/dash/*.json，和訊號帳本 data/ledger/
  backtest_regime.py  三種用法依盤勢標籤的回測 → data/backtest/score_static.json
  prices.py / backtest.py  yfinance 還原日 K 與第一版回測（一次性，用 backtest-prices.yml 跑）
  tests/           離線測試 (含一份 2026/10 真實資料)
data/
  holdings/00981A.csv ...   每檔 ETF 每日完整持股
  etf_daily.csv             ETF 收盤價 / 成交量 / 規模
  etf_list.csv              目前追蹤清單
  reports/YYYY-MM-DD.md     每日報告 (latest.md 是最新)
  derived/                  給網頁用：changes_latest / cross_latest / etf_flows
  market/2026-12.csv ...    官方收盤、當日均價、成交值、投信買賣超（只留曾被持有的台股，另有 TAIEX、TRI）
  derived/dash/             看盤系統用的 6 個檔（aetf_meta / builds / stocks / etfs / score / ledger）
  ledger/builds.csv         2026-12-24 起每一筆建倉當天記下，只新增、不改寫
  ledger/regime.csv         看盤系統當天的趨勢與盤勢情景標籤，同樣只新增
  status.json               最近一次執行狀態
```

## 怎麼用

**本機**（雙擊 `Run_V2.bat`）
- 第一次會自動回補全部歷史（32 檔 × 一年多，約 1–2 分鐘）
- 之後每次只抓最近 10 天，重複抓不會重複寫
- `Run_V2.bat --notify`：跑完推播 Telegram（`.env` 已建好，token 是從 V10 搬過去的；`.env` 不會被上傳）

**GitHub Actions（建議）**
1. workflow 已在 repo 的 `.github/workflows/etf-daily.yml`（本機改了程式要推上去時用 `Publish_V2.bat`）
2. GitHub repo → Actions → **Active ETF daily** → Run workflow 先手動跑一次
3. 要推播：Settings → Secrets and variables → Actions → 新增 `TG_TOKEN`、`TG_CHAT_ID`
4. 之後每個交易日 20:00、22:00、隔天 08:30 自動跑，資料直接 commit 回 repo

**每天晚上自動跳記事本**（本機）
- 雙擊一次 `Setup_Daily_Report.bat`：登記 Windows 排程，週一到週五 21:00 執行 `Daily_Report.bat`
  (從 GitHub 拉最新資料 → 用記事本打開 `data/reports/latest.md`)，並刪掉舊的 `Alpha_Daily_Engine` 排程
- 電腦要開機並登入才會跳出來；錯過的那天不會補跳，雙擊 `Sync_From_GitHub.bat` 隨時看最新的

## 報告怎麼讀

1. **申贖溫度計**：每檔 ETF 的單位數變化（規模/收盤價估）。這是散戶資金流向，最該盯的部位指標
2. **主動共振買進 / 賣出**：同一天 ≥2 家 ETF 主動買（或賣），已扣申贖
3. **主動買超 / 賣超金額 Top**：跨 ETF 加總的主動金額
4. **近 5 日累積**：經理人分好幾天建倉 / 出清會在這裡浮出來
5. **新建倉 / 出清**：權重 ≥ 0.05% 才列，濾掉 1 張的佔位部位
6. **連續主動加碼**：同一檔 ETF 連續 ≥3 天主動買
7. **申贖造成的被動買賣**：等比例放大，不是選股，但會真的進市場

## 看盤系統「主動 ETF」區塊

每個交易日 22:13 由看盤系統的排程觸發這個 workflow，跑完把 `data/derived/dash/` 的 6 個檔換上看盤系統；隔天 07:22 再補一次。手動跑：

```
gh workflow run etf-daily.yml -R Hdinrd/Active-ETF --ref main -f regime="2026-12-24,空頭,弱勢整理" -f market_days=5
```

2026-12-24 修正的兩個算法問題，會影響更早的報告：

1. **規模晚一天**：pocket.tw 在第 t 天公布的規模是 t−1 的。原本直接相除，價格大動的日子會算出假的申贖；現在用 `單位數(t) = 規模(t+1 公布) ÷ 收盤(t)`，所以最新一天的申贖要等隔天。
2. **配股、分割被當成加碼**：緯穎 2026-09-02 配股後每 1 股變 2.98 股，19 檔 ETF 被誤判成主動買進。`core.share_events` 用「至少 3 檔持有者（倍數夠大時 2 檔）的股數同時乘上同一個倍數、每股權重反向變動」認出來，並把舊股數換成新股本。

定義（和看盤系統頁面上的文字一致）：

- **建倉**：前一日權重不到 0.25% 時出現主動買進就開始；主動賣出、資料缺口、連 3 個揭露日沒買就結束。
- **庫存均價（估）**：移動平均成本。期初庫存用首次揭露當天的均價，之後增加的部分用當日均價加權，賣出不改。和籌碼小宇對 00981A 的 26 檔，誤差中位數 0.3%、最大 4.4%。
- **帳本計分**：建倉隔天收盤進場、抱 20 個交易日，和加權股價報酬指數（含息）比。
  隔天 13:00 以後才拿到的持股，當時買不到，標「太晚，不計分」。
- **跟單開關**：趨勢是多頭、而且盤勢情景不是「多頭警訊」才開；標籤由看盤系統的排程傳進來，記在 `ledger/regime.csv`。
- `aetf_brief.json` 是推播要用的幾行字；`ok` 是 true 代表持股、行情、投信、標籤都到齊，隔天早上就不用再補。

回測結論（2025/5–2026/11，2,190 筆）：跟建倉平均 +3.0%，比大盤 −0.4%（95% 區間 −2.1 ～ +2.2），沒有證據；所以在看盤系統裡只當候選名單，不當買進訊號。分段數字在 `data/backtest/regime_periods.csv`。

## 已知限制

- 單位數用「規模 / 收盤價」估，含折溢價誤差；持股估的 k 只抓得到「等比例」申贖，申贖先進出現金的部分抓不到
- 權重只到 0.01%，小部位換算的金額不準
- 依賴 pocket.tw 的 API 格式；改版時 `fetch_pocket.py` 會先退回「逐頁攔截」模式（只抓得到當天）
- GitHub Actions 的機器在美國，pocket.tw 如果擋海外 IP，就改回本機排程跑 `Run_V2.bat`
