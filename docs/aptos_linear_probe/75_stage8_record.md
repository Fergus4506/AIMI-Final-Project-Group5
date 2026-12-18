# Stage 8｜最終驗證紀錄

2026-12-18（臺灣） · experiment/aptos-linear-probe · 起點 280a56b · run01

[計畫](72_stage8_execution_plan.md) · [標準](73_stage8_acceptance_criteria.md) · [驗收清單](76_stage8_completed.md) · [報告](../../reports/DR_Research_Final_Stage8.pdf) · [彙總](../../reports/aptos_linear_probe/stage8/run01/summary.csv) · [配對結果](../../reports/aptos_linear_probe/stage8/run01/contrasts.csv)

## 結論

40% M6 在 APTOS 觀察追平全標註 M1，同預算比較有正向證據。IDRiD 正確率低於兩組 LP，外測品質未通過。只對固定模型及本次資料下結論。沒有回調、追加候選或跨種子投票。

| 資料集 | 方法 | 正確率 | Macro-F1 | QWK |
|---|---|---:|---:|---:|
| APTOS | M0 | 81.71% | 61.62% | 0.8790 |
| APTOS | M1 | 83.57% | 65.72% | 0.8955 |
| APTOS | M6 | 84.95% | 68.05% | 0.9054 |
| IDRiD | M0 | 54.37% | 38.23% | 0.5814 |
| IDRiD | M1 | 52.43% | 31.23% | 0.5905 |
| IDRiD | M6 | 45.63% | 36.38% | 0.5402 |

| 正確率差（百分點） | M6 − M1 [95% 區間] | M6 − M0 [95% 區間] |
|---|---:|---:|
| APTOS | +1.38 [−0.67, +3.38] | +3.24 [+1.57, +4.86] |
| IDRiD | −6.80 [−12.94, −0.32] | −8.74 [−14.89, −2.27] |

- APTOS 的 M1 重現 585/700，M6 依 17、42、2026 答對 598、590、596 張。相較 M1 的區間跨零，不能宣稱優於或等效。M6 的第 3 級平均召回為 28.57%，低於 M1 的 34.29%。
- IDRiD 的 M1 為 54/103，M6 為 46、50、45 張。第 0 級 M6 合計判對 47/102 次，M1 為 29/34。M6 種子 17 第 3 級為 0/19，M0 三個種子和 M1 第 1 級都是 0/5。所有方法外測皆有零召回。M6 在外測的 Macro-F1 高於 M1，但差值區間跨零，且低於 M0。
- 以 7007、PCG64 分資料集依真實等級配對重抽 2,000 次。先平均種子差，再取線性插值百分位數。區間未納入重訓、病人群聚、選模和多重比較。兩套資料曾做近鄰前測，APTOS 曾評估 LP。無可靠病人 ID，無法排除近似影像或預訓練重疊。
- 開發集反覆選模。標註預算為模擬，953 對 2,383，含 421 張開發標註後節省約 51%。A1 使用 4,167 張無分級輸入。未證實最低可行比例、T5 獨立貢獻或臨床適用性。

## 執行、授權及異常

使用者先要求執行，另明確回覆「核准兩套測試集單次評分」。盲審簽核後同一批次各讀取一次。以下證據位於本機 artifacts/aptos_lp/stage8/run01，禁止提交。時間依本機紀錄，實作及複核部分並行。

- G0–G1 採專案 .venv、Python 3.12、RTX 4070，起始可用顯存約 9,829 MiB，磁碟空間約 270 GB。設定與 28 個檔案雜湊通過。origin.json 保存來源套件與腳本，authorization.json 保存授權範圍。首次合成演練在系統暫存區改名發生 WinError 650，改用專案磁碟後通過。正式資料未受影響。
- G2 實際使用專案 python 執行 scripts/stage8_blind.py。從已驗證的原始特徵快取只取識別碼及參考特徵，從照片重做 A0 和 A1 推論，A0 逐張核對餘弦相似度 > 0.999。一次共用兩個主幹的各自特徵，逐組原子保存。載入後 G0–G2 約 78.4 秒。blind.json 封存 19 檔，SHA-256 為 fbdd503f38cdef295fed072b2e8b547127390d15bf8717a3b02a467a60d66836。獨立複核者 blindreview 在 16:34:34 簽署 review.json。
- G3 先對 scripts/stage8_score.py 做無標籤預檢，再以 --authorized-once 執行一次。16:34:56 完成，score.lock、兩份 entry、success.json 及配對輸出保留。不得再次執行評分或移除鎖。僅限本機保存的配對來源與影像對應不得散布。
- G4–G5 使用 scripts/stage8_analyze.py 讀取已封存的配對結果。獨立複核者 16:35:56 完成 independent.json，以另一種 QWK 計算方式及逐項重抽複算，最大誤差 2.22e−16。14 組、350 格、96 列配對、32 區間、12 組改判及 15 筆匿名案例均通過。案例以事前順序選取，無法據此推測臨床成因。
- G6 最終報告共 19 頁，逐頁渲染檢查，另附 12 張 PNG 和 Stage 7 補充 QWK。qa.json 保存彙總檔 LF 雜湊及異常，簽核見完成清單。實驗輸出只包含去識別表格、固定圖表及匿名例號。

## 只重建本次報表

從儲存庫根目錄執行。模型與評分程式皆使用 .venv。PDF 排版另用隨附的 ReportLab 4.4.10 執行環境，不改動實驗套件。以下以 $rt 指向具備 ReportLab 的 Python。需要 Windows 微軟正黑體與 Poppler 的 pdftoppm。

```powershell
& .venv/Scripts/python.exe scripts/plot_stage7_qwk.py
& $rt scripts/stage8_report.py
& .venv/Scripts/python.exe scripts/stage8_export.py
```

報表程式只適用本次封存版本。歷史段落與研究結論依本次結果撰寫，數表及區間由已提交的彙總重建。先後兩次生成的 PDF SHA-256 一致。summary.csv 與 contrasts.csv 使用原刻度，報告的正確率及 Macro-F1 差值乘 100 為百分點，QWK 不乘 100。
