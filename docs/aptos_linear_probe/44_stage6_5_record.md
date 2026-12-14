# Stage 6.5｜訓練輪次與正則化實驗紀錄

[計畫](41_stage6_5_execution_plan.md) · [驗收](42_stage6_5_acceptance_criteria.md) · [完成清單](45_stage6_5_completed.md) · [結果目錄](../../reports/aptos_linear_probe/stage6_5/run02/)

2026-12-14，experiment/aptos-linear-probe，起點 f58665b05235ad682bd8f3bf29ebd9fb8d838df6。核准調整後的技術驗收通過。10% 主假設未通過。40% D-Count 兩個配方達到歷史全標註 LP 的平均 Accuracy。6.4B 未啟動，Stage 7 暫停。

## 判定

10% 為主，40% 為可行性分析。F 固定 100 輪、E 由訓練內折選輪，兩者 weight decay 0.01。W、EW 分別沿用 F、E 的輪次，改用 0.10。每列為同一批 421 張驗證影像在三個種子的結果。Accuracy 和 Macro-F1 以百分比表示，正確數分母 1,263，DR 3 分母 63。全標註 LP 為 351/421，Accuracy 83.37%，Macro-F1 66.73%，DR 3 為 7/21。

| 標註 | 模型 | 配方 | 正確數 | Accuracy | Macro-F1 | DR 3 正確 |
|---|---|---|---:|---:|---:|---:|
| 10% | C-Match | F | 1,013 | 80.21 | 58.80 | 15 |
| 10% | C-Match | E | 1,002 | 79.33 | 55.22 | 10 |
| 10% | C-Match | W | 1,013 | 80.21 | 58.96 | 15 |
| 10% | C-Match | EW | 1,002 | 79.33 | 55.22 | 10 |
| 10% | D-Count | F | 1,000 | 79.18 | 57.89 | 16 |
| 10% | D-Count | E | 1,001 | 79.26 | 54.87 | 12 |
| 40% | C-Match | F | 1,023 | 81.00 | 64.54 | 24 |
| 40% | C-Match | E | 1,050 | 83.14 | 65.58 | 17 |
| 40% | C-Match | W | 1,020 | 80.76 | 64.18 | 23 |
| 40% | C-Match | EW | 1,051 | 83.21 | 65.66 | 17 |
| 40% | D-Count | F | 1,047 | 82.90 | 67.67 | 32 |
| 40% | D-Count | E | 1,053 | 83.37 | 67.20 | 21 |
| 40% | D-Count | W | 1,051 | 83.21 | 67.84 | 31 |
| 40% | D-Count | EW | 1,053 | 83.37 | 67.23 | 21 |

### 選輪的影響

- 10% C-Match 最終輪次依種子 17、42、2026 分別為 50、20、20。相對 F 改變 −5、+5、−11 次，救回 39 次、改錯 50 次。CE 從 0.712 降至 0.569，但準確率下降 0.87 個百分點，Macro-F1 下降約 3.58 個百分點。僅勝歷史 A0，未穩定勝 F、A1 或 C3。
- 40% C-Match 選到 50、30、10 輪，淨增 +14、+11、+2 次。E 穩定勝 F，DR 2 判對數由 256 升到 280，DR 3 卻由 24 降到 17。比全標註參照少 3 次，未穩定勝歷史 A1 和 C3。
- 40% D-Count E 判對 352、356、345 張，合計 1,053 次。相對 F 為 +5、+10、−9，合計 +6，未達 +13。DR 3 Recall 由 50.79% 降至 33.33%。E 和 EW 達到歷史準確率門檻，均未穩定勝 F。D-Count 是次要對照，未重新驗證其共享機制，不能追認為主要方法。
- 加大 weight decay 時，兩個預算均無任何頭在 W 對 F 或 EW 對 E 穩定勝出。即使 40% C-Match 的 EW 勝 F 和 W，也沒有證據把改善歸給加大 weight decay。

### 損失與判級

在 10% 訓練外折，C-Match、C-Class、D-Count 分別有 2/3 種子同時出現訓練損失下降、留出 CE 上升及正確數下降。C-Mean 為 0/3。C-CAB 留出 CE 在三種子都惡化，第 100 輪比第 20 輪的正確數卻分別為 −3、+11、+3，持續判錯樣本的平均最高機率上升約 0.24 至 0.29。後期信心變大可以伴隨更高損失，不能只憑損失曲線判定分類能力退步。外折診斷與最終驗證分開解讀。

依計畫保留 10% A0、40% A1。三次預測重用影像，驗證集也曾用於開發。達到歷史平均值無法證明統計等效、未見資料泛化或臨床效果。未開啟測試集。

## 執行、偏離與驗收

- Planner 鎖定條件、整合、調度與驗收。低成本 Executor 分工 CPU 選參、單條軌跡、外折診斷、評估與獨立複算。資料與實驗暫存均在 repo，使用 .venv、Python 3.12.14、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、NumPy 2.3.5。pip check 通過。RTX 4070 12 GiB，環境檢查時可用 RAM 約 8.51 GiB、顯存 10.85 GiB，D 槽可用約 260 GiB。
- 台北時間約 20:59 啟動環境紀錄，21:14 開始 GPU 正式程序，約 22:00 完成擬合，22:03:21 單次解封。約 64 分鐘至解封，包含重現失敗檢查與等待範圍確認。預跑以完整子集大小估算約 72 分鐘，內折實際訓練列較少。每種負載暖機 5 批計時 50 批。CPU 選參與來源檢查並行，90 次搜尋、5,400 次擬合共 475.69 秒，9 次依 A-Safe 規則回退。
- 6.4 封存 1,183 檔核對完成。10% 種子 17 試跑兩頭的外折與全子集判級一致。40% C-CAB 種子 17 外折 0 有 2/193 張判級不一致。標籤、γ、更新批序相同，重跑原始函式兩次，與舊機率最大差為 0.1823、0.1372。觀察到數值不穩定，未確定底層原因。
- 經使用者核准，run01 保存失敗版本，run02 逐檔校驗並沿用 2,160 個未受影響檢查點，排除失敗組的 20 個檢查點。只對 40% C-CAB 全三種子、全部配方採確定性運算，預設 CUBLAS_WORKSPACE_CONFIG 為 :4096:8，關閉 cuDNN benchmark，啟用 deterministic 與 torch.use_deterministic_algorithms。重複第一折全部五個檢查點的機率完全相同。另重載 6.4 C-CAB 六設定全部原始模型，逐張判級相符。確定性重訓 F 與 6.4 的 40% 外折分歧分別 12、3、7 次，最終分歧 15、6、0 次。此區塊所有比較只供探索。其餘 F 的外折及最終判級完全一致。
- 獨立複查 810 條正式軌跡、4,050 個狀態、180 次選輪、120 份驗證機率、139 個混淆矩陣、168 個配對、56 個門檻和 40 列交互作用。詳見 scope.json、reproduction.csv、choices.csv、gamma.csv、diagnostic_*.csv、summary.csv、paired_pp.csv、gates.csv、integrity.json。報表不含逐圖 ID。

## 本機執行紀錄

依 11 的隔離設定使用 repo 根目錄 .venv/Scripts/python.exe，預設參數 -I -B，需匯入同目錄模組的 gamma 與 diag 用 -s -B 並清除 PYTHONPATH。開頭設 OMP、MKL、OPENBLAS、NUMEXPR 執行緒各 1。CPU 用 CUDA_VISIBLE_DEVICES=-1，GPU 依序使用裝置 0。舊封存不可覆寫。下列為本次實際次序，復驗既有結果只需讀取彙總及核對雜湊，勿重複解封。

1. 在 artifacts/aptos_lp/stage6_5/run01/env 保存環境，執行 scripts/stage65_gamma.py、stage65_setup.py、stage65_checks.py。執行 stage65_train.py 至 40% C-CAB 的停止點。run01/failure.json 記錄原函式兩次複測與逐輪損失差。
2. 保留 run01，複製 env、gamma、fit（排除 40% C-CAB）、sources.json、synthetic.json、calibration.json、failure.json 至同層 run02。執行 stage65_resume.py 接續其餘頭，stage65_cab.py 執行核准的確定性區塊。原始與承接檢查點 SHA-256 已配對核對，彙整 scope.json 及 gamma.csv。
3. stage65_replay.py 逐條重算選擇、重載模型並產生無標籤預測。stage65_diag.py 產生訓練診斷。stage65_review.py seal 完成封存，stage65_review.py evaluate 單次讀驗證真值，呼叫 stage65_eval.py 與 stage65_verify.py。報表在 reports/aptos_linear_probe/stage6_5/run02/。模型、逐圖輸出與完整執行資訊僅在本機。
