# Stage 6.3｜自適應序位分類的驗證紀錄

2026-12-14（臺灣），experiment/aptos-linear-probe，起點 d1cdc68，正式 run02。[原計畫](31_stage6_3_execution_plan.md) · [驗收標準](32_stage6_3_acceptance_criteria.md) · [已執行清單](35_stage6_3_completed.md)

**技術驗收通過，D6 在兩種預算都未通過候選門檻，亦未追平全標註。** 10% 保留 A0，40% 保留歷史 A1。Stage 7 暫停。下列均為同一批 421 張開發驗證圖，三種子等權，1,263 是預測次數，不能當作獨立病人。未讀內外測試資料。

## 主要結果

表內為 Accuracy / Macro-F1（%），括號為 DR 3 判對次數，分母 63。全標註 LP 為 351/421，83.37 / 66.73，DR 3 為 7/21。全標註僅有歷史彙總，不作逐圖配對。

| 方法 | 10% 標註 | 40% 標註 |
|---|---:|---:|
| A0 | 78.07 / 50.08（4） | 81.55 / 63.29（21） |
| 歷史 A1 | 79.02 / 52.36（6） | 82.66 / 66.38（27） |
| C0 | 79.02 / 52.82（6） | 82.26 / 62.98（19） |
| C3 | 78.86 / 54.49（6） | 82.98 / 66.74（25） |
| C4 | 78.94 / 55.54（8） | 82.74 / 65.73（22） |
| D0-W 類別加權 | 77.04 / 56.05（17） | 80.60 / 64.29（30） |
| D1 共享 | 77.43 / 46.55（0） | 80.05 / 52.64（0） |
| D2 獨立 | 78.62 / 51.90（10） | 82.50 / 63.13（20） |
| D3a 等權 | 79.33 / 51.88（5） | 82.11 / 59.96（12） |
| D4 兩側平均 | 79.49 / 52.16（5） | 82.34 / 60.90（14） |
| **D6 完整方法** | **79.33 / 52.14（5）** | **82.19 / 60.26（12）** |

[完整平均表](../../reports/aptos_linear_probe/stage6_3/run02/summary.csv) · [逐種子結果](../../reports/aptos_linear_probe/stage6_3/run02/seeds.csv) · [混淆矩陣](../../reports/aptos_linear_probe/stage6_3/run02/confusion.csv) · [全標註參照](../../reports/aptos_linear_probe/stage6_3/run02/historical_full.csv)

| 預算 | 種子 | D6 判對 / 421 | DR 3 判對 / 21 | 相對 C0 淨判對 | DR 2 新增錯誤 / 救回 |
|---|---|---:|---:|---:|---:|
| 10% | 17 | 329 | 0 | −3 | 9 / 5 |
| 10% | 42 | 339 | 3 | +4 | 4 / 22 |
| 10% | 2026 | 334 | 2 | +3 | 11 / 5 |
| 40% | 17 | 345 | 1 | −1 | 5 / 3 |
| 40% | 42 | 343 | 4 | −4 | 6 / 5 |
| 40% | 2026 | 350 | 7 | +4 | 5 / 8 |

- 10% 合計 1,002，距候選最低 1,011 差 9 次，距追平 1,053 差 51 次（4.04 個百分點）。相對 A0 多 16 次，Macro-F1 高 2.06 點，但種子 17 的 DR 3 召回為零。相對 C0、歷史 A1 各只多 4 次，相對 C3 多 6 次且 Macro-F1 低 2.35 點。
- 40% 合計 1,038，距候選最低 1,061 差 23 次，距追平差 15 次（1.19 點）。相對 A0 多 8 次但 Macro-F1 低 3.03 點。相對 C0、歷史 A1、C3 分別少 1、6、10 次，Macro-F1 分別低 2.71、6.11、6.47 點。
- 相對 C0，10% 與 40% 的 MAE 分別由 0.290 降至 0.282、0.238 降至 0.230。跨兩級以上錯誤分別由 92 降至 90、69 降至 62。這支持錯誤距離縮小的描述，不能當作準確率達標。

[配對差與改判](../../reports/aptos_linear_probe/stage6_3/run02/paired_pp.csv) · [門檻](../../reports/aptos_linear_probe/stage6_3/run02/gates.csv) · [決策](../../reports/aptos_linear_probe/stage6_3/run02/decisions.csv)

## 機制檢查

1. D6 的 I 權重在 10% 為 0.375–0.510，40% 為 0.435–0.527。相對各半融合，兩預算分別只改變 5、2 次判級，判對數淨增 0、1 次。D3b、D3c 的判對次數分別是 1,003、998 和 1,040、1,041，D6 無穩定優勢。
2. 相對 D4，兩預算各少判對 2 次。相對 D5，10% 多 2 次，40% 全部判級相同。相對輪移權重，分別多 2、1 次。未能支持取較弱側、樣本量收縮或界線對應的獨立貢獻。
3. 40% 僅穩定勝過 D1，未能同時超越 D2 和 P。D0-W 兩預算抓到更多 DR 3 但犧牲準確率。無法主張 D6 解決了少數級問題，亦不將事後最佳對照換成主方法。
4. D6 投影後 DR 3 機率為零的次數分別為 234、310，但在真值 DR 3 上都是 0 次。不能把漏判直接歸因於投影將真類別機率歸零。

[消融結論](../../reports/aptos_linear_probe/stage6_3/run02/mechanisms.csv) · [逐界線權重及剔折範圍](../../reports/aptos_linear_probe/stage6_3/run02/weights.csv) · [投影診斷](../../reports/aptos_linear_probe/stage6_3/run02/projection.csv)

### 事後診斷：D1 是否有機會判出 DR 3？

D1 六組共 2,526 次預測中從未輸出 DR 3。檢查已保存的全子集模型後發現，六組的切點都使 DR 3 沒有可勝出的區間。以下僅解釋這六個 D1，不能推廣到所有序位分類器，也不能斷言這是 D6 未通過的唯一原因。

令共享分數為 s，四個截距為 b，q_j=sigmoid(s+b_j)。令 z=exp(s+b₃)，a=exp(b₂−b₃)，h=exp(b₁−b₃)。則 p₂=q₁−q₂、p₃=q₂−q₃、p₄=q₃。依平手取低級，DR 3 至少須同時滿足下列兩式。

- p₃ > p₂ 要求 z > (h−2a+1)/(ah−2h+a)。
- p₃ ≥ p₄ 要求 z ≤ (a−2)/a。

六組分母皆正，下限介於 0.797–0.940，上限僅 0.335–0.376。兩條件無交集。另以每組 20,001 個正值核對不等式。詳見[區間表](../../reports/aptos_linear_probe/stage6_3/run02/shared_region.csv)與[診斷程式](../../scripts/diagnose_shared_ordinal.py)。

後續若繼續研究，優先在訓練折內檢查各等級是否有可勝出區間，再比較保留五分類判別能力的主頭搭配序位輔助損失。此為待討論假設，尚未修改方法、再訓練或追加驗證。

## 執行、偏離與驗收

- P1–P3。主審負責計畫鎖定、擬合、封存與決策。兩名 Executor 分別負責獨立投影複驗和解封評估。原暫存區空白，保留既有規劃，排除 ideas.md、plan.md。31–33 是執行前雜湊鎖定版本，完成註記另存 35。P4–P5 以階段提交及 SHA 回報為證。
- E1–E6。repo .venv Python 3.12.14、NumPy 2.3.5、PyTorch 2.11.0+cu128。pip check 通過，freeze 與版本在 run02/env。隔離模式、單 CPU 執行緒、離線，未使用 GPU。初始可用 RAM 約 14.09 GiB，D 槽 264.7 GiB，GPU 可用 9,888 MiB、負載 0%，GPU 校準不適用。A1、抽樣、折號與 6.1 封存通過雜湊檢查。
- G1 合成測試發現 LBFGS 可能因目標值變化小而先停止，D1 梯度 2.51e−6 未過。正式鎖定前補上保留參數、重設曲率歷史的續算，原 300 次迭代、500 次評估及梯度門檻不變。另修正 D1 儲存為 388 個參數及張量匯出。正式運行共有 4 次曲率重設，最大梯度約 9.21e−7。獨立投影實作及錯排 ID 測試通過。
- E7。run01 首組量測峰值時 Windows 程序控制代碼型別錯誤。保留失敗紀錄，修正量測後在 run02 重跑該組，24 個陣列逐值相同。正式首組 13.56 秒，外推 203.6 秒。六組共 2,580 次正式擬合，計時 119.08 秒，峰值 581.46 MiB。另有 run01 首組 430 次技術重跑成本，不計入正式比較。40% 耗時約為 10% 的兩倍，低於按張數線性估的四倍。計時不含啟動、合成測試及報告。
- G3。封存前獨立重算融合與 C0 判級，重載模型核對全部 30 個基礎頭，檢查 72 份預測及雜湊。臺灣時間 08:26:06 一次解封。獨立核對 96 列指標與 30 項門檻。歷史選參與本階段不同，歷史結果僅按原版本比較。未使用任何測試集。[擬合紀錄](../../reports/aptos_linear_probe/stage6_3/run02/fits.csv) · [完整性摘要](../../reports/aptos_linear_probe/stage6_3/run02/integrity.json)

## 重現

依 [共用環境](11_stage4_8_decision_plan.md) 初始化 PowerShell。使用保留本機前階段輸入的乾淨副本，建立空的 artifacts/aptos_lp/stage6_3/run02/env 並保存環境快照。勿覆蓋既有 run02。每步成功才可續行，已有封存時只執行 report 的 check，不再解封。

```powershell
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:PIP_NO_INDEX='1'
& $python -I -B scripts/stage63_run.py check
& $python -I -B scripts/stage63_run.py first
& $python -I -B scripts/stage63_run.py rest
& $python -I -B scripts/stage63_run.py seal
& $python -I -B scripts/stage63_report.py check
& $python -I -B scripts/stage63_report.py evaluate
& $python -I -B scripts/diagnose_shared_ordinal.py
```
