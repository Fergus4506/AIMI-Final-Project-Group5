# Stage 5.1｜20 輪是否太短？注意力有沒有幫助？

[計畫](16_stage5_1_execution_plan.md) · [驗收](17_stage5_1_acceptance_criteria.md) · [Checklist](18_stage5_1_checklist.md) · [數據](../../reports/aptos_linear_probe/stage5_1/run01/)

**技術驗收通過，保留同預算全圖線性探測 B0，Stage 6 暫停。** 原本的低學習率搭配 20 輪確實限制表現。延長訓練後，注意力仍未穩定超越 B0 和相同訓練方式的平均特徵對照 B2-P。少數級補測也未通過雙對照。

## G1｜重現與延長

在相同的 421 張 APTOS 驗證影像上，以下為種子 17、42、2026 的平均百分比。固定 AdamW、1e-4、普通交叉熵。平台欄為第 100 輪起檢查驗證損失、至第 200 輪觸發早停的種子數。

| 標註 | 方法 | 訓練 Accuracy 20 → 100 | 驗證 Accuracy 20 → 100 | 驗證 Macro-F1 20 → 100 | 平台 |
|---|---|---:|---:|---:|---:|
| 10% | B2-P | 54.76 → 73.95 | 54.71 → 71.73 | 18.06 → 30.92 | 0/3 |
| 10% | B3 | 60.92 → 79.27 | 60.17 → 72.53 | 23.37 → 35.15 | 2/3 |
| 10% | B4 | 58.68 → 83.47 | 57.24 → 74.03 | 20.81 → 40.01 | 3/3 |
| 40% | B2-P | 71.39 → 80.52 | 70.07 → 78.23 | 30.05 → 49.00 | 0/3 |
| 40% | B3 | 74.33 → 85.66 | 73.08 → 77.36 | 32.47 → 49.80 | 3/3 |
| 40% | B4 | 74.85 → 90.77 | 73.56 → 78.07 | 35.17 → 55.29 | 3/3 |

六組各三個種子的訓練及驗證 Accuracy 同升，皆支持 20 輪不足，沒有符合 G1 過擬合判準的種子。40% B4 在第 100 輪已出現 12.70 點訓練與驗證落差，仍需留意。B2-P 六條及 10% B3 種子 2026 達上限，平台未確認。不能據此認定全部收斂或將殘餘差距全歸因於不平衡。

![固定學習率下的驗證曲線](../../reports/aptos_linear_probe/stage5_1/run01/learning.png)

## G2｜同輪比較和等額搜尋

三欄學習率為驗證 Accuracy 的第 20 → 100 輪。最後一欄為各種子從 12 個候選選出後的平均 Accuracy / Macro-F1，單位均為 %。

| 標註 | 方法 | 1e-4 | 5e-4 | 1e-3 | 搜尋 |
|---|---|---:|---:|---:|---:|
| 10% | B2-P | 54.71 → 71.73 | 71.65 → 77.04 | 74.58 → 77.36 | 77.75 / 50.82 |
| 10% | B3 | 60.17 → 72.53 | 72.29 → 72.76 | 73.16 → 71.73 | 74.43 / 42.43 |
| 10% | B4 | 57.24 → 74.03 | 73.95 → 72.37 | 74.11 → 72.92 | 75.38 / 47.60 |
| 40% | B2-P | 70.07 → 78.23 | 77.91 → 80.84 | 80.13 → 81.08 | 81.63 / 61.13 |
| 40% | B3 | 73.08 → 77.36 | 77.83 → 75.61 | 76.80 → 73.32 | 78.23 / 53.43 |
| 40% | B4 | 73.56 → 78.07 | 77.67 → 76.72 | 77.28 → 77.75 | 79.41 / 56.38 |

- **參照**。B0 在 10%、40% 分別為 78.07 / 50.08、81.55 / 63.29。B2 十視角平均加 L-BFGS 為 78.38 / 52.35、81.39 / 59.06。全標註 LP 凍結特徵抽取器，用全部訓練標註擬合線性分類器，驗證 Accuracy 351/421（83.37%），Macro-F1 66.73%。各少標註方案平均皆未追平。
- **訓練設定**。即使沒有注意力，B2-P 第 20 輪也明顯落後。固定主比較 B2-P 比 B2 低 6.65、3.17 點，搜尋後差距縮至 −0.63、+0.24 點。優化器、正則化和停止方式均有差異。提高學習率能加速初期學習，但 10% B4 在 1e-3 延長至 100 輪反而掉 1.19 點。
- **注意力**。固定比較 B4 比 B3 高 1.50、0.71 點。10% 兩者三個種子均未辨識出任何 DR 3（每次 21 張），40% 未達 1 點。只有 40% 搜尋時 B4 對 B3 通過穩定提升（+1.19 點），仍輸給 B2-P 和 B0。兩預算均無對 B0 的穩定或局部改善。40% 搜尋 B2-P 僅比 B0 高 0.08 點，Macro-F1 低 2.16 點。
- B0、B2 各選四個 C，各 AdamW 方法選三個學習率 × 四個輪次。重複用同一驗證集挑選及比較會使估計偏樂觀，無法推論獨立測試集或跨資料集表現。

## G3｜少數級補測

10% 的 B3、B4 均因 DR 3、4 有零召回且至少兩個種子達平台而觸發，依預定順序取 B3。40% 僅 B3 觸發（種子 17 的 DR 3 為零）。各新增 18 條，固定 1e-4 第 100 輪。

| 標註 | B3 處理 | Accuracy | Macro-F1 | DR 2 召回 | DR 3 召回 | 同處理 B2-P Accuracy |
|---|---|---:|---:|---:|---:|---:|
| 10% | 普通 CE | 72.53 | 35.15 | 82.28 | 0.00 | 71.73 |
| 10% | 加權 CE | 64.92 | 44.99 | 39.94 | 22.22 | 68.73 |
| 10% | Focal | 74.51 | 40.54 | 84.38 | 0.00 | 74.74 |
| 10% | 平衡抽樣 | 65.00 | 45.95 | 42.64 | 25.40 | 66.67 |
| 40% | 普通 CE | 77.36 | 49.80 | 82.28 | 4.76 | 78.23 |
| 40% | 加權 CE | 71.26 | 52.47 | 47.45 | 31.75 | 74.27 |
| 40% | Focal | 77.91 | 52.35 | 80.78 | 7.94 | 80.21 |
| 40% | 平衡抽樣 | 71.65 | 53.38 | 48.35 | 39.68 | 72.92 |

以 10% B3 普通 CE → 平衡抽樣為例，三次驗證合計，DR 1、3、4 誤判為 2 分別從 83、57、81 次降到 22、23、32 次。反向 DR 2 誤判為 1、3、4 從 7、0、5 次升到 73、33、60 次。同一張圖可計三次。Focal 在 10% 未救回 DR 3，40% 只增加 0.55 點 Accuracy。沒有一項 B3 變體勝過同處理 B2-P，依規則停止。

## G0、G4｜環境、驗收與重現

- 2026-12-13，experiment/aptos-linear-probe，起點 f13725d770df40bad69af9ee752f00195b74e4a2。Planner 執行與複核，Executor 撰寫獨立驗證器並另行審查配對。納入既有 5.1 計畫與索引，排除 plan.md、ideas.md。
- run01 使用 repo .venv 的 Python 3.12.14，28 項套件核對及 pip check 通過，CPU 單執行緒，GPU 校準不適用。起始可用 RAM 14.40 GiB、磁碟 264.10 GiB。快取雜湊、形狀、順序、六份子集與驗證清單通過，訓練與驗證 ID 及像素雜湊交集為零。未讀內外測試資料。
- 10% 每輪 8 步，40% 每輪 30 步。首批 B3 扣除首次啟動後約 0.017、0.051 秒/輪。初估 180–330 秒，90 條累計 269.29 秒（含前段重現一次，不含獨立驗收與撰寫報告）。無重跑。
- 12 組原始重現的 48 個候選指標一致，第 20 輪逐圖一致。重載核對 54 條主實驗、36 條補測的保存點、注意力、初始摘要、批次順序與步數，按逐圖預測重算 216 個候選、18 個選模結果，全數通過。原始輸出與環境紀錄在 artifacts/aptos_lp/stage5_1/run01，權重在 models/stage5_1/run01，均留本機。
- summary.csv 為平均，selection.csv 為各種子選模，paired.csv、diagnosis.csv 的差值為百分點。curves.csv 含首輪和每五輪訓練與驗證指標，完整逐輪值留在本機。checkpoints.csv 及 zero_recall.csv 列比較點與停止點的錯誤和零召回。decisions.json、rescue.csv 記觸發及結果，B2-P 自身無同處理對照，beats_matched 與 passes 的 False 表示不適用。

在具備前置快取、清單和 Stage 5 結果的乾淨工作副本執行[主計畫](11_stage4_8_decision_plan.md)環境初始化。重現時只帶入 scripts、docs 及前置輸入，勿帶入已提交的 reports/aptos_linear_probe/stage5_1/run01 或本機 5.1 產物，避免同名目錄衝突。已有完整本機結果時，初始化後只需執行 `& $python -B -s scripts/stage51_verify.py --report`。

```powershell
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
function Invoke-Stage51Python {
    & $python -B -s @args
    if ($LASTEXITCODE) { throw 'Stage 5.1 failed' }
}
Invoke-Stage51Python scripts/stage51_train.py replay
Invoke-Stage51Python scripts/stage51_verify.py --initial
New-Item -ItemType Directory -Force artifacts/aptos_lp/stage5_1/run01/env
New-Item -ItemType File artifacts/aptos_lp/stage5_1/run01/env/replay.ok
Invoke-Stage51Python scripts/stage51_train.py main
Invoke-Stage51Python scripts/stage51_verify.py
Invoke-Stage51Python scripts/stage51_results.py --gate
Invoke-Stage51Python scripts/stage51_train.py rescue
Invoke-Stage51Python scripts/stage51_verify.py
Invoke-Stage51Python scripts/stage51_results.py
Invoke-Stage51Python scripts/stage51_plot.py
Invoke-Stage51Python scripts/stage51_verify.py --report
```
