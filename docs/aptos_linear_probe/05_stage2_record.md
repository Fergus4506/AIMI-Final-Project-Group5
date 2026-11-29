# APTOS 階段二｜線性探測結果

訓練使用 2,383 張 APTOS 訓練圖的既有 RETFound-Green 384 維快取。驗證集為 421 張，內測沿用前測的 700 張。5-NN 與線性頭使用同一訓練池。由驗證集 Macro-F1 選出 C=0.1（66.73%），再用已鎖定的權重評估內測。

## 全標註基準

| 700 張 APTOS 內測 | Macro-F1 | Accuracy |
|---|---:|---:|
| 線性分類頭 | 65.72% | 83.57% |
| 同預算 5-NN | 55.62% | 79.29% |
| 多數類別 | 13.56% | 51.29% |

線性頭對 5-NN 的 Macro-F1 差值為 **+10.10 個百分點**。以真實等級分層、同影像配對重抽 2,000 次，95% 百分位區間為 **+4.64 至 +15.48 個百分點**。這是固定模型對這批內測樣本的估計。APTOS 的病人識別不可得，且本內測集曾用於前測。

| DR 等級 | 線性頭判對／總數（Recall） | 5-NN 判對／總數（Recall） |
|---|---:|---:|
| 0 | 354 / 359（98.61%） | 353 / 359（98.33%） |
| 1 | 28 / 68（41.18%） | 25 / 68（36.76%） |
| 2 | 163 / 184（88.59%） | 156 / 184（84.78%） |
| 3 | 12 / 35（34.29%） | 11 / 35（31.43%） |
| 4 | 28 / 54（51.85%） | 10 / 54（18.52%） |

第 3 級被低估 17 張（5-NN 為 18 張），這 17 張均被判成第 2 級。第 4 級被低估 26 張（5-NN 為 44 張），其中 20 張被判成第 2 級。五級 Recall 均大於零，配對區間下界高於零，符合將線性頭作為後續追趕基準的判讀條件。

線性頭內測混淆矩陣（列為真實等級、欄為預測等級）。

| 真實等級 | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| 0 | 354 | 4 | 1 | 0 | 0 |
| 1 | 7 | 28 | 31 | 0 | 2 |
| 2 | 3 | 7 | 163 | 7 | 4 |
| 3 | 0 | 0 | 17 | 12 | 6 |
| 4 | 0 | 2 | 20 | 4 | 28 |

## 低標註驗證曲線

每個子集各自從零初始化，獨立搜尋同一組 C 值。以固定 421 張驗證圖選模與計分，以下為驗證結果。

| 預算 | 訓練張數 | 種子 17 | 種子 42 | 種子 2026 | Macro-F1 平均 ± 樣本標準差 | 平均 Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| 5% | 119 | 49.67% | 46.60% | 54.18% | 50.15% ± 3.81 個百分點 | 75.06% |
| 10% | 238 | 48.30% | 54.74% | 55.13% | 52.72% ± 3.84 個百分點 | 76.72% |
| 20% | 476 | 56.41% | 59.10% | 59.31% | 58.27% ± 1.62 個百分點 | 79.02% |
| 40% | 953 | 66.34% | 63.26% | 60.27% | 63.29% ± 3.04 個百分點 | 81.55% |
| 100% | 2,383 | — | — | — | 66.73%（固定訓練池） | 83.37% |

## 執行環境及證據

套件索引未能提供原定的 scikit-learn。本次在專案 `.venv`（Python 3.12.14、NumPy 2.3.5）以 NumPy 實作 L-BFGS，目標是平均負對數概似加上權重平方和除以 2NC，截距不受正則化。優化期間以各次訓練子集的平均向量做中心化，輸出權重時將位移吸收到截距，推論使用原始全圖向量。全標註 4 次與低標註 48 次擬合皆達梯度停止條件。

全標註腳本耗時 **1.69 秒**，低標註腳本耗時 **1.86 秒**。這兩個數字包含相應預測及輸出，使用單執行緒 BLAS 和既有快取。

- `artifacts/aptos_lp/stage2_full/` 保存模型、選模設定、各 C 的收斂紀錄、驗證與內測逐張預測、三方法混淆矩陣和配對區間。
- `artifacts/aptos_lp/stage2_low/` 保存 12 組驗證預測，以及各子集與 C 候選的 Macro-F1、Accuracy、Recall 和混淆矩陣。

從 repo 根目錄重現。若目的目錄已存在，換用新的輸出目錄。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r docs/aptos_linear_probe/requirements-stage2.txt
& $python -m pip check
$env:OPENBLAS_NUM_THREADS = '1'
& $python scripts/run_aptos_lp_stage2.py --stage1 artifacts/aptos_lp/stage1_venv --pilot .worktrees/retfound-green/artifacts --mode full --output artifacts/aptos_lp/stage2_full_replay
& $python scripts/run_aptos_lp_stage2.py --stage1 artifacts/aptos_lp/stage1_venv --pilot .worktrees/retfound-green/artifacts --mode low --output artifacts/aptos_lp/stage2_low_replay
```

## 重繪 PNG 圖表

在 Windows PowerShell 7 從 repo 根目錄執行。預設讀取本次評估產物，四張獨立圖表（模型比較、各級 Recall、混淆矩陣、標註比例學習曲線）的 PNG 會寫到 `reports/aptos_linear_probe/`。重繪其他實驗時，可傳入 `-FullMetrics`、`-LowMetrics` 和 `-OutputDirectory`。全標註結果的 `locked_config.json` 須與對應的 `metrics.json` 放在一起。

```powershell
./scripts/render_aptos_lp_stage2_charts.ps1
```
