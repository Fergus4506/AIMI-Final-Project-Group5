# Stage 5｜全圖、切塊與注意力的驗證結果

2026-12-13 · experiment/aptos-linear-probe · 起點 3cfdce2

**結案決策：兩個預算都保留 B0 全圖 LP。** 10% 的 B2 有局部價值，但沒有達到推進門檻。B3 及唯一補救 B4 均出現零召回。Stage 6 可獨立比較 A0、A1、A2，兩個預算都不啟動 A3。以下只涉及同一批 421 張 APTOS 驗證影像，沒有新增內測或外測預測。

## 實驗結果

三種子 17、42、2026 等權平均，單位為 %。全標註 LP 驗證 Accuracy 83.37、Macro-F1 66.73。差值按未四捨五入結果計算。

| 組別 | 參數量 | 10% Acc | 10% Macro-F1 | 40% Acc | 40% Macro-F1 |
|---|---:|---:|---:|---:|---:|
| B0 原始全圖 LP | 1,925 | 78.07 | 50.08 | **81.55** | **63.29** |
| B1 裁黑邊全圖 LP | 1,925 | 78.23 | 52.25 | 81.08 | 62.07 |
| B2 十視角平均 LP | 1,925 | **78.38** | **52.35** | 81.39 | 59.06 |
| B3 共享注意力 | 26,629 | 60.17 | 23.37 | 73.08 | 32.47 |
| B4 類別注意力 | 26,885 | 57.24 | 20.81 | 73.56 | 35.17 |

### 為什麼沒有推進 B2

- 10% 下 B2 距全標註仍差 4.99 個百分點。對 B0 的 Accuracy 增益為 0.32 個百分點，低於預設 1 點。種子 17、42 各多判對 4 張，2026 少判對 4 張。Macro-F1 依序改變 +6.67、+7.03、−6.89 點。平均改善 2.27 點，符合局部價值條件。
- 10% 下 DR 1 平均 Recall 從 32.50% 升至 42.50%。DR 3 每個種子的判對張數從 0、0、4 變為 1、2、1（每次共 21 張），平均仍為 6.35%。B1 仍有一個種子未判對任何 DR 3。
- 40% 下 B2 只有種子 17 達到 351/421，與全標註相同。跨種子 Accuracy 下降 0.16 點，Macro-F1 下降 4.23 點，DR 3 Recall 從 33.33% 降到 11.11%。單一種子的結果不能作為追平證據。

### 注意力與補救

B3 在兩個預算的三個種子均未正確辨識任何 DR 1 和 DR 3，依規則只補測 B4。10% 時 B3、B4 的預測均只出現 0、2 兩級。40% 時 B4 相對 B3 的 Accuracy 增加 0.48 點，但仍沒有判對 DR 3。兩種注意力的 12 組實驗都選到最後一個候選輪次。訓練損失從首輪到末輪下降，不能據此認定過擬合。分類頭、優化器與訓練步數均與 LP 不同，本輪不足以單獨判定注意力機制無效。

下表以三次驗證的錯誤次數加總，同一張影像可能出現三次。10% 下注意力組較少將 DR 1 判成 2，也未增加判對數，須同時看其他錯誤方向。

| 預算與方法 | 1→2 | 2→1 | 3→2 | 2→3 |
|---|---:|---:|---:|---:|
| 10% B0 | 56 | 19 | 48 | 3 |
| 10% B2 | 48 | 20 | 47 | 4 |
| 10% B3 | 9 | 0 | 34 | 0 |
| 10% B4 | 6 | 0 | 28 | 0 |
| 40% B0 | 44 | 35 | 39 | 8 |
| 40% B2 | 42 | 18 | 46 | 3 |
| 40% B3 | 80 | 1 | 62 | 0 |
| 40% B4 | 70 | 1 | 61 | 0 |

探索性分析按原始短邊分組。10% 時 B2 相較 B0 在短邊至少 1,176 像素的 269 張圖上增加 1.73 點，在低於 1,176 像素的 152 張圖上下降 2.19 點。40% 時分別為 +1.12 與 −2.41 點。未控制各組分級與影像來源分布，不能據此判定因果或事後修改選模規則。

## 執行與驗收紀錄

1. 依 [鎖定協定](14_stage4_record.md) 使用 repo 根目錄 .venv 與 RTX 4070。起始可用 RAM 11.06 GiB、磁碟 257.33 GiB、顯存 2,342 MiB。套件清單與 Stage 4 一致。執行器與驗收分工，Planner 在正式擬合前修正初稿的資料範圍、視角及選模方式。
2. 抽查 12 組訓練圖。160×160 預覽中最大 RGB 通道大於 12 視為前景，每軸取前景占比至少 3% 的區間，兩端各留原尺寸 4%，不足半軸即保留該軸。既有全圖與裁切全圖前處理相同。所有影像逐張驗證 RGB 雜湊。1,435 張未改邊界影像的全圖向量與原快取最低餘弦相似度約 0.9999999。
3. 同批 40 張訓練圖，比較未裁切的單視角與共用解碼十視角 CPU 準備，兩次平均各 1.60 和 1.82 秒，核對九塊排列。正式抽取用四個讀取執行緒，凍結權重，每批 8 個視角。暖機 5 批，50 批校準 2.47 秒。2,804 張原圖共 28,040 個視角，按批段合計 277.90 秒，含 GPU 前向與傳輸 171.74 秒、等待資料 101.05 秒。區段末最低可用顯存 1,276 MiB，PyTorch 保留峰值 282 MiB。不同時段負載有波動。
4. 快取為 float32 [2804, 10, 384]，第 0 項是 392 全圖，其他九項由 1,176×1,176 影像依列切割。SHA-256 為 64251c490fbc562ac9741bedb401d4e64dbbbcb460ca34fe9f92cf819954028f。未標註池未參與本輪。
5. B0–B2 用原 Stage 2 求解器。B3、B4 固定 64 維 tanh 投影、含全圖的十視角 softmax，B4 為每級獨立分配權重。兩者均以 CPU、未加權交叉熵、AdamW、學習率 1e-4、weight decay 0.01、batch 32 執行 20 輪。僅以第 5、10、15、20 輪的驗證 Accuracy 選模，平手取較早者。30 組共 120 個候選，擬合與計分合計約 12.70 秒。
6. 核對原始清單、逐圖預測、注意力總和、最佳候選與 B0 對照。重新載入 30 組權重，全部重現各 421 筆預測，12 組注意力一致。程式及摘要納入 Git。影像、權重、原始特徵、逐圖預測與裁切範例留在本機。

## 證據與重現

[平均與各級 Recall](../../reports/aptos_linear_probe/stage5/run01/report.md) · [逐種子指標](../../reports/aptos_linear_probe/stage5/run01/metrics.csv) · [配對差值](../../reports/aptos_linear_probe/stage5/run01/paired.csv) · [解析度](../../reports/aptos_linear_probe/stage5/run01/resolution.csv) · [注意力摘要](../../reports/aptos_linear_probe/stage5/run01/weights.csv) · [同圖注意力比較](../../reports/aptos_linear_probe/stage5/run01/attention.png)

注意力示例取 seed 42、驗證清單每級第一張。B4 展示真實級別對應的權重，推論本身同時計算五級。圖示僅呈現權重分配，不能證明病變定位。

依 [環境初始化](11_stage4_8_decision_plan.md) 執行。下列命令適用於完成 Stage 4 的新副本。既有 run01 不覆寫。主輸出位於 artifacts/aptos_lp/stage5/，各組權重位於 models/stage5/run01/。env/run01 保存環境及計時，heads/run01 含訓練曲線與預測。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
New-Item -ItemType Directory artifacts/aptos_lp/stage5/env/run01
& $python -B -s scripts/stage5_decode.py run01
& $python -B -s scripts/stage5_features.py
```

抽取腳本會等待檢查 features/run01 下的 crop.png、calibration.json。確認裁切和顯存後，在該資料夾建立 approved 檔案才會繼續。中斷後以 --resume 續跑同設定。每步結束檢查退出碼，失敗即停。

```powershell
& $python -B -s scripts/stage5_heads.py
& $python -B -s scripts/stage5_audit.py --initial
# 此次零召回觸發 B4
& $python -B -s scripts/stage5_heads.py --b4
& $python -B -s scripts/stage5_audit.py
& $python -B -s scripts/stage5_examples.py run01
```

audit/run01/final 的平均表與三份 CSV 複製至 reports/aptos_linear_probe/stage5/run01/ 供查閱。
